import {defineConfig} from "vitest/config";

export default defineConfig({
  test: {include: ["quant/**/*.test.ts"], testTimeout: 180_000}
});
