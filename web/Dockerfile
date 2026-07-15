# Production web image: builds the React UI (calling the backend directly
# at VITE_API_URL, see src/lib/config.ts) and serves the static bundle with
# nginx's own default config — no proxy needed since the browser talks to
# the backend container directly. Separate image from the backend so each
# can be built/deployed/scaled independently (see local/docker-compose.yml's
# "app" profile).

FROM node:22-slim AS build

WORKDIR /web
COPY package.json package-lock.json ./
RUN npm ci
COPY . .

ARG VITE_API_URL
ENV VITE_API_URL=$VITE_API_URL
RUN npm run build

FROM nginx:1.27-alpine AS runtime

COPY --from=build /web/dist /usr/share/nginx/html

EXPOSE 80
