import { S3Client } from "@aws-sdk/client-s3";

import { config } from "./config.js";


export const s3 = new S3Client({
  region: config.s3.region,
  ...(config.s3.endpoint
    ? {
        endpoint: config.s3.endpoint,
        forcePathStyle: config.s3.forcePathStyle,
      }
    : {}),
});
