import { GoogleGenAI } from "@google/genai";
import type { ImageProvider } from "./Provider.js";
import type { GenerateRequest, GenerateResult, GeneratedImage } from "../types.js";
import { config } from "../config.js";

// AvalAI (آوال‌آی) — واسط ایرانی سازگار با SDK بومی Google GenAI.
// از همان کلاینت @google/genai استفاده می‌کنیم ولی baseUrl را به AvalAI می‌زنیم.
// مزیت: دسترسی مستقیم از ایران + پرداخت ریالی (بدون نیاز به دور زدن تحریم).
export class AvalaiProvider implements ImageProvider {
  readonly name = "avalai";
  private client: GoogleGenAI | null = null;

  isConfigured(): boolean {
    return Boolean(config.avalai.apiKey);
  }

  private getClient(): GoogleGenAI {
    if (!this.client) {
      this.client = new GoogleGenAI({
        apiKey: config.avalai.apiKey,
        httpOptions: {
          baseUrl: config.avalai.baseUrl,
          apiVersion: config.avalai.apiVersion,
        },
      });
    }
    return this.client;
  }

  async generate(req: GenerateRequest, prompt: string): Promise<GenerateResult> {
    const isPro = req.quality === "pro";
    const model = isPro ? config.avalai.modelPro : config.avalai.modelStandard;
    const imageSize = isPro
      ? config.avalai.imageSizePro
      : config.avalai.imageSizeStandard;

    // ورودی چندتصویری: محصول (+ مدل اختیاری) (+ پس‌زمینه اختیاری) + پرامپت متنی
    const parts: any[] = [
      { inlineData: { mimeType: req.productMimeType, data: req.productImageBase64 } },
    ];
    if (req.modelImageBase64 && req.modelMimeType) {
      parts.push({
        inlineData: { mimeType: req.modelMimeType, data: req.modelImageBase64 },
      });
    }
    if (req.backgroundImageBase64 && req.backgroundMimeType) {
      parts.push({
        inlineData: {
          mimeType: req.backgroundMimeType,
          data: req.backgroundImageBase64,
        },
      });
    }
    parts.push({ text: prompt });

    const response = await this.getClient().models.generateContent({
      model,
      contents: [{ role: "user", parts }],
      config: {
        responseModalities: ["IMAGE"],
        // کنترل رزولوشن (1K / 2K / 4K) — از طریق SDK بومی قابل اعتمادتر از مسیر سازگار با OpenAI است.
        imageConfig: imageSize ? { imageSize } : undefined,
      } as any,
    });

    const images: GeneratedImage[] = [];
    const candidateParts = response.candidates?.[0]?.content?.parts ?? [];
    for (const part of candidateParts) {
      if (part.inlineData?.data) {
        images.push({
          imageBase64: part.inlineData.data,
          mimeType: part.inlineData.mimeType ?? "image/png",
        });
      }
    }

    if (images.length === 0) throw new Error("AvalAI هیچ تصویری برنگرداند");
    return { images, provider: this.name, model };
  }
}
