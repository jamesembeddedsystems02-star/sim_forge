# Runs the MCP server in the cloud, for ChatGPT and Claude. Put HTTPS in front of it.
FROM python:3.13-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY simforge ./simforge
RUN pip install --no-cache-dir .
RUN useradd --create-home app
USER app
ENV PORT=8000
CMD ["sh", "-c", "exec simforge mcp --http --host 0.0.0.0 --port $PORT"]
