import { randomUUID } from "node:crypto";
import { PassThrough, type Readable } from "node:stream";
import { Upload } from "@aws-sdk/lib-storage";
import busboy from "busboy";
import type { Request, Response } from "express";
import mime from "mime-types";
import { config } from "./config.js";
import { s3 } from "./s3.js";
import ampq from "amqplib";

const MAX_UPLOAD_BYTES = 50 * 1024 * 1024;
const MAX_FILES = 10;
const ALLOWED_EXTENSIONS = new Set(["pdf", "txt", "md", "csv", "doc", "docx", "xlsx", "ppt", "jpg", "jpeg", "png", "webp"]);
const DEFAULT_CONTENT_TYPE = "application/octet-stream";

interface UploadedFile {
  filename: string;
  key: string;
  contentType: string;
  bytes: number;
  location: string | undefined;
}

interface FailedFile {
  filename: string;
  error: string;
}

function sanitizeFilename(raw: string): string {
  const base = raw.split(/[\\/]/).pop()?.trim() ?? "";

  return base
    .replace(/[\u0000-\u001f\u007f]/g, "")
    .replace(/[^a-zA-Z0-9._-]+/g, "_")
    .replace(/^\.+/, "")
    .slice(0, 120);
}

function extensionOf(filename: string): string {
  const dot = filename.lastIndexOf(".");

  return dot === -1 ? "" : filename.slice(dot + 1).toLowerCase();
}

function connectToRabbitMQ() {
  return ampq.connect(config.rabbitmq.url);
}

function sendToRabbitMQ(channel: ampq.Channel, queue: string, message: object) {
  const msgBuffer = Buffer.from(JSON.stringify(message));
  channel.sendToQueue(queue, msgBuffer, { persistent: true });
  channel.close();
}

async function storeFile(
  part: Readable,
  rawFilename: string,
  clientMimeType: string,
  uploaded: UploadedFile[],
  failed: FailedFile[],
): Promise<void> {
  const filename = sanitizeFilename(rawFilename);

  const reject = (error: string) => {
    part.resume();
    failed.push({ filename: filename || rawFilename || "(unnamed)", error });
  };

  if (!filename) {
    reject("File part had no usable filename");
    return;
  }

  const extension = extensionOf(filename);

  if (!ALLOWED_EXTENSIONS.has(extension)) {
    reject(`Unsupported file type ".${extension}"`);
    return;
  }
  const documentId = randomUUID();
  const contentType =
    clientMimeType || mime.lookup(filename) || DEFAULT_CONTENT_TYPE;
  const key = `${config.s3.prefix}/${documentId}-${filename}`;

  const body = new PassThrough();
  let bytes = 0;
  let tooLarge = false;

  part.on("data", (chunk: Buffer) => {
    bytes += chunk.length;
  });

  part.on("limit", () => {
    tooLarge = true;
    body.destroy(new Error("payload too large"));
  });

  part.pipe(body);

  try {
    const result = await new Upload({
      client: s3,
      params: {
        Bucket: config.s3.bucket,
        Key: key,
        Body: body,
        ContentType: contentType,
        Metadata: { "original-filename": filename },
      },
    }).done();

    const connection = await connectToRabbitMQ();
    const channel = await connection.createChannel();
    const queue = config.rabbitmq.queue;
    const queuePayload = {
      documentId,
      storageUrl: `s3://${config.s3.bucket}/${key}`,
      fileType: extension,
      filename,
    }

    sendToRabbitMQ(channel, queue, queuePayload);

    uploaded.push({
      filename,
      key,
      contentType,
      bytes,
      location: result.Location,
    });
  } catch (error) {
    part.resume();

    if (tooLarge) {
      failed.push({
        filename,
        error: `File exceeds the ${MAX_UPLOAD_BYTES} byte limit`,
      });
      return;
    }

    console.error(`Upload failed for ${filename}`, error);
    failed.push({ filename, error: "Upload failed" });
  }
}

// TODO: Trigger RabbitMQ job
export function uploadFile(req: Request, res: Response) {
  if (!req.is("multipart/form-data")) {
    res.status(415).json({ error: "Expected a multipart/form-data body" });
    return;
  }

  const uploaded: UploadedFile[] = [];
  const failed: FailedFile[] = [];
  const pending: Promise<void>[] = [];
  let seenFiles = 0;
  let replied = false;

  const bb = busboy({
    headers: req.headers,
    limits: { fileSize: MAX_UPLOAD_BYTES, files: MAX_FILES },
  });

  bb.on("file", (_field, part, info) => {
    seenFiles += 1;
    pending.push(
      storeFile(part, info.filename ?? "", info.mimeType, uploaded, failed),
    );
  });

  bb.on("filesLimit", () => {
    failed.push({
      filename: "(additional files)",
      error: `Only ${MAX_FILES} files are accepted per request`,
    });
  });

  bb.on("error", (error: unknown) => {
    if (replied) {
      return;
    }

    replied = true;
    console.error("Malformed multipart body", error);

    req.unpipe(bb);
    res.on("finish", () => {
      if (!req.readableEnded) {
        req.destroy();
      }
    });
    res.status(400).json({ error: "Could not parse the multipart body" });
  });

  bb.on("close", () => {
    void (async () => {
      await Promise.all(pending);

      if (replied) {
        return;
      }

      replied = true;

      if (seenFiles === 0) {
        res.status(400).json({ error: "Request contained no files" });
        return;
      }

      res.status(failed.length === 0 ? 201 : 207).json({
        uploaded,
        failed,
      });
    })();
  });

  req.pipe(bb);
}
