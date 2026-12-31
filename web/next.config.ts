import type { NextConfig } from "next";

// Built to plain files in web/out. The Python service sends them, so Node is not needed to run.
const config: NextConfig = {
  output: "export",
  // For `npm run dev`: calls go to the Python service on port 8000.
  ...(process.env.NODE_ENV === "development" && {
    output: undefined,
    rewrites: async () => [{ source: "/api/:path*", destination: "http://127.0.0.1:8000/api/:path*" }],
  }),
};
export default config;
