const apiInternalUrl = (
  process.env.API_INTERNAL_URL || "http://127.0.0.1:8000"
).replace(/\/$/, "");

const nextConfig = {
  agentRules: false,
  turbopack: {
    root: process.cwd()
  },
  async rewrites() {
    return [
      {
        source: "/api/v1/:path*",
        destination: `${apiInternalUrl}/api/v1/:path*`
      },
      {
        source: "/health",
        destination: `${apiInternalUrl}/health`
      },
      {
        source: "/ready",
        destination: `${apiInternalUrl}/ready`
      }
    ];
  }
};

export default nextConfig;
