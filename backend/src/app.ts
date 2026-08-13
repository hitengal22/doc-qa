import cors from "cors";
import express from "express";

import { config } from "./config.js";
import { uploadFile } from "./upload.js";

const app = express();

app.use(cors());

app.post("/upload", uploadFile);

app.use(express.json());

app.get("/", (req, res) => {
  res.send("Document QA Backend is running...");
});

app.listen(config.port, () => {
  console.log(`Server is running on port ${config.port}`);
});
