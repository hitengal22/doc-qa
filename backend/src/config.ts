
function required(name: string): string {
  const value = process.env[name]?.trim();

  if (!value) {
    throw new Error(
      `Missing required environment variable ${name}. ` +
        `Copy .env.example to .env and fill it in.`,
    );
  }

  return value;
}

export const config = {
  port: Number(process.env.PORT ?? 3000),
  s3: {
    region: required("AWS_REGION"),
    bucket: required("S3_BUCKET"),
    prefix: process.env.S3_PREFIX?.replace(/^\/+|\/+$/g, "") || "uploads",
    endpoint: process.env.S3_ENDPOINT?.trim() || undefined,
    forcePathStyle: process.env.S3_FORCE_PATH_STYLE === "true",
  },
  rabbitmq: {
    url: required("RABBITMQ_URL"),
    queue: required("RABBITMQ_QUEUE"),
  }
} as const;
