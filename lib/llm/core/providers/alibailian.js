import { createOpenAICompatible } from '@ai-sdk/openai-compatible';
import BaseClient from './base.js';

/**
 * Fetches model metadata including max_total_tokens from the Ali Bailian API.
 * @param {string} endpoint - API endpoint
 * @param {string} apiKey - API key
 * @param {string} model - Model name
 * @returns {Promise<{max_total_tokens: number}|null>}
 */
async function fetchAliBailianModelInfo(endpoint, apiKey, model) {
  try {
    const response = await fetch(`${endpoint}/models/${model}`, {
      method: 'GET',
      headers: {
        'Authorization': `Bearer ${apiKey}`,
        'Content-Type': 'application/json'
      }
    });
    if (!response.ok) return null;
    const data = await response.json();
    const maxTotalTokens = data?.data?.max_total_tokens || data?.max_total_tokens || null;
    if (maxTotalTokens == null) return null;
    return { max_total_tokens: Number(maxTotalTokens) };
  } catch {
    return null;
  }
}

/**
 * Clamps max_tokens to not exceed modelMaxTotalTokens.
 * Returns the original value if modelMaxTotalTokens is not available.
 * @param {number} maxTokens
 * @param {number|null} modelMaxTotalTokens
 * @returns {number}
 */
function clampMaxTokens(maxTokens, modelMaxTotalTokens) {
  if (modelMaxTotalTokens == null || modelMaxTotalTokens <= 0) return maxTokens;
  return Math.min(maxTokens, modelMaxTotalTokens);
}

/**
 * Parses an API error response body for the max_tokens limit error.
 * Returns the corrected max_tokens value if found, otherwise null.
 * @param {string} errorText
 * @returns {number|null}
 */
function parseMaxTokensFromError(errorText) {
  try {
    const json = JSON.parse(errorText);
    const message = json?.error?.message || json?.message || '';
    const match = message.match(/max_model_len\s*=\s*max_total_tokens\s*=\s*(\d+)/i);
    if (match) return parseInt(match[1], 10);
    const altMatch = message.match(/max_total_tokens\s*=\s*(\d+)/i);
    if (altMatch) return parseInt(altMatch[1], 10);
  } catch {
    // not JSON, ignore
  }
  return null;
}

/**
 * Ali Bailian (阿里百炼) Provider
 * Uses createOpenAICompatible to support providerOptions
 * Reference: https://github.com/vercel/ai/issues/6037
 */
class AlibailianClient extends BaseClient {
  constructor(config) {
    super(config);
    this.qwen = createOpenAICompatible({
      name: 'qwen',
      apiKey: this.apiKey,
      baseURL: this.endpoint
    });
    this._modelInfoCache = new Map();
  }

  /**
   * Returns a cached model info object or null.
   * @param {string} model
   * @returns {{max_total_tokens: number}|null}
   */
  _getCachedModelInfo(model) {
    return this._modelInfoCache.get(model) || null;
  }

  /**
   * chat (普通输出)
   * Automatically fetches model metadata and clamps max_tokens to max_total_tokens.
   * Retries with a corrected max_tokens if the API returns a max_tokens limit error.
   */
  async chat(messages, options = {}) {
    const requestedMaxTokens = options.max_tokens || this.modelConfig.max_tokens;
    let modelInfo = this._getCachedModelInfo(this.model);
    let effectiveMaxTokens = requestedMaxTokens;

    // Fetch model info if not cached
    if (!modelInfo) {
      modelInfo = await fetchAliBailianModelInfo(this.endpoint, this.apiKey, this.model);
      if (modelInfo) {
        this._modelInfoCache.set(this.model, modelInfo);
      }
    }

    // Clamp max_tokens to model's max_total_tokens if known
    if (modelInfo && modelInfo.max_total_tokens) {
      effectiveMaxTokens = clampMaxTokens(requestedMaxTokens, modelInfo.max_total_tokens);
    }

    const formattedMessages = this._formatMessagesForVision(messages);
    const requestBody = {
      model: this.model,
      messages: formattedMessages,
      temperature: options.temperature || this.modelConfig.temperature,
      top_p: options.topP !== undefined ? options.topP : options.top_p || this.modelConfig.top_p,
      max_tokens: effectiveMaxTokens,
      enable_thinking: options.enable_thinking !== undefined ? options.enable_thinking : false
    };

    try {
      const response = await fetch(`${this.endpoint}/chat/completions`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${this.apiKey}`
        },
        body: JSON.stringify(requestBody)
      });

      if (!response.ok) {
        const errorText = await response.text();
        // If we hit the max_tokens limit error and haven't already clamped, retry with correct limit
        const correctedLimit = parseMaxTokensFromError(errorText);
        if (correctedLimit && modelInfo && modelInfo.max_total_tokens !== correctedLimit) {
          modelInfo = { max_total_tokens: correctedLimit };
          this._modelInfoCache.set(this.model, modelInfo);
          effectiveMaxTokens = Math.min(requestedMaxTokens, correctedLimit);
          requestBody.max_tokens = effectiveMaxTokens;
          const retryResponse = await fetch(`${this.endpoint}/chat/completions`, {
            method: 'POST',
            headers: {
              'Content-Type': 'application/json',
              Authorization: `Bearer ${this.apiKey}`
            },
            body: JSON.stringify(requestBody)
          });
          if (!retryResponse.ok) {
            throw new Error(`阿里百炼 API 调用失败: ${retryResponse.status} ${await retryResponse.text()}`);
          }
          const retryData = await retryResponse.json();
          return {
            text: retryData.choices[0]?.message?.content || '',
            finishReason: retryData.choices[0]?.finish_reason || 'stop',
            usage: {
              promptTokens: retryData.usage?.prompt_tokens || 0,
              completionTokens: retryData.usage?.completion_tokens || 0,
              totalTokens: retryData.usage?.total_tokens || 0
            }
          };
        }
        throw new Error(`阿里百炼 API 调用失败: ${response.status} ${errorText}`);
      }

      const data = await response.json();
      return {
        text: data.choices[0]?.message?.content || '',
        finishReason: data.choices[0]?.finish_reason || 'stop',
        usage: {
          promptTokens: data.usage?.prompt_tokens || 0,
          completionTokens: data.usage?.completion_tokens || 0,
          totalTokens: data.usage?.total_tokens || 0
        }
      };
    } catch (error) {
      console.error('阿里百炼 API 调用错误:', error);
      throw error;
    }
  }

  /**
   * 重写 _convertJson 方法，支持视觉模型
   * 覆盖父类方法，保持标准 OpenAI 格式
   */
  _convertJson(messages) {
    return this._formatMessagesForVision(messages);
  }

  /**
   * 格式化消息，支持视觉模型的图片内容
   * 保持标准 OpenAI 格式，不使用 experimental_attachments
   */
  _formatMessagesForVision(messages) {
    return messages.map(msg => {
      // 非 user 角色直接返回
      if (msg.role !== 'user') {
        return {
          role: msg.role,
          content: typeof msg.content === 'string' ? msg.content : JSON.stringify(msg.content)
        };
      }

      // 处理 user 消息
      // 如果 content 是字符串，直接返回
      if (typeof msg.content === 'string') {
        return {
          role: 'user',
          content: msg.content
        };
      }

      // 如果 content 是数组（包含文本和图片），保持标准 OpenAI 格式
      if (Array.isArray(msg.content)) {
        const formattedContent = msg.content.map(item => {
          if (item.type === 'text') {
            return {
              type: 'text',
              text: item.text
            };
          } else if (item.type === 'image_url') {
            return {
              type: 'image_url',
              image_url: {
                url: item.image_url.url
              }
            };
          }
          return item;
        });

        return {
          role: 'user',
          content: formattedContent
        };
      }

      // 默认情况
      return msg;
    });
  }
}

module.exports = AlibailianClient;
