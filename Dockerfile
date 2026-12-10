FROM node:22-bookworm-slim AS web
WORKDIR /app
RUN npm install -g pnpm@10.24.0
COPY package.json pnpm-lock.yaml ./
RUN pnpm install --frozen-lockfile
COPY index.html vite.config.js ./
COPY src/ src/
COPY public/ public/
RUN pnpm build

FROM python:3.12-slim
WORKDIR /app
ENV HOST=0.0.0.0 PORT=5186 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OPENCV_IO_MAX_IMAGE_PIXELS=16777216
COPY server/requirements.txt server/
RUN pip install --no-cache-dir -r server/requirements.txt
COPY server/ server/
COPY --from=web /app/dist/ dist/
USER 65534:65534
EXPOSE 5186
CMD ["python", "server/app.py"]
