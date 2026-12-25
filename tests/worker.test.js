import test from "node:test";
import assert from "node:assert/strict";
import { webcrypto } from "node:crypto";
import worker from "../src/index.js";

if (!globalThis.crypto) globalThis.crypto = webcrypto;

const allow = { limit: async () => ({ success: true }) };
const deny = { limit: async () => ({ success: false }) };

function makeEnv(overrides = {}) {
  return {
    ACCESS_PASSWORD: "uma-senha-de-teste-longa",
    SESSION_SECRET: "segredo-de-teste-com-mais-de-trinta-e-dois-caracteres",
    AUTH_LIMITER: allow,
    CHAT_LIMITER: allow,
    RESEARCH_LIMITER: allow,
    ...overrides
  };
}

function request(path, { method = "GET", body, cookie, origin = "https://apollo.test" } = {}) {
  const headers = new Headers();
  if (body !== undefined) headers.set("Content-Type", "application/json");
  if (cookie) headers.set("Cookie", cookie);
  if (origin) headers.set("Origin", origin);
  return new Request(`https://apollo.test${path}`, {
    method,
    headers,
    body: body === undefined ? undefined : JSON.stringify(body)
  });
}

async function authenticatedCookie(env = makeEnv()) {
  const response = await worker.fetch(request("/api/login", {
    method: "POST",
    body: { password: env.ACCESS_PASSWORD }
  }), env);
  assert.equal(response.status, 200);
  return response.headers.get("Set-Cookie").split(";")[0];
}

test("health informa configuração sem revelar segredos", async () => {
  const response = await worker.fetch(request("/api/health"), makeEnv());
  const body = await response.json();
  assert.equal(response.status, 200);
  assert.equal(body.ok, true);
  assert.equal(body.accessConfigured, true);
  assert.equal(body.modelConfigured, false);
  assert.equal("ACCESS_PASSWORD" in body, false);
  assert.equal("SESSION_SECRET" in body, false);
});

test("login rejeita senha incorreta e cria cookie HttpOnly para senha válida", async () => {
  const env = makeEnv();
  const wrong = await worker.fetch(request("/api/login", {
    method: "POST",
    body: { password: "incorreta" }
  }), env);
  assert.equal(wrong.status, 401);

  const ok = await worker.fetch(request("/api/login", {
    method: "POST",
    body: { password: env.ACCESS_PASSWORD }
  }), env);
  assert.equal(ok.status, 200);
  assert.match(ok.headers.get("Set-Cookie"), /HttpOnly/);
  assert.match(ok.headers.get("Set-Cookie"), /SameSite=Strict/);
});

test("sessão válida é reconhecida e requisições sem sessão são recusadas", async () => {
  const env = makeEnv();
  const anonymous = await worker.fetch(request("/api/chat", {
    method: "POST",
    body: { messages: [{ role: "user", content: "Oi" }] }
  }), env);
  assert.equal(anonymous.status, 401);

  const cookie = await authenticatedCookie(env);
  const session = await worker.fetch(request("/api/session", { cookie }), env);
  assert.equal((await session.json()).authenticated, true);
});

test("origens externas são recusadas", async () => {
  const response = await worker.fetch(request("/api/login", {
    method: "POST",
    body: { password: "qualquer" },
    origin: "https://site-externo.test"
  }), makeEnv());
  assert.equal(response.status, 403);
});

test("limite de chat bloqueia excesso antes de chamar o provedor", async () => {
  const env = makeEnv({ CHAT_LIMITER: deny, GROQ_API_KEY: "nao-usada-no-teste" });
  const cookie = await authenticatedCookie(env);
  const response = await worker.fetch(request("/api/chat", {
    method: "POST",
    cookie,
    body: { messages: [{ role: "user", content: "Explique uma função." }] }
  }), env);
  assert.equal(response.status, 429);
});

test("chat não faz chamada externa quando a chave do provedor não existe", async () => {
  const env = makeEnv();
  const cookie = await authenticatedCookie(env);
  const response = await worker.fetch(request("/api/chat", {
    method: "POST",
    cookie,
    body: { messages: [{ role: "user", content: "Explique uma função." }] }
  }), env);
  assert.equal(response.status, 503);
});

test("validação de pesquisa bloqueia hosts não aprovados e endereços locais", async () => {
  const env = makeEnv({ BROWSER: { quickAction: async () => { throw new Error("não deveria ser chamado"); } } });
  const cookie = await authenticatedCookie(env);

  const external = await worker.fetch(request("/api/research", {
    method: "POST",
    cookie,
    body: { url: "https://example.com", question: "Resumo" }
  }), env);
  assert.equal(external.status, 400);

  const local = await worker.fetch(request("/api/research", {
    method: "POST",
    cookie,
    body: { url: "https://127.0.0.1/admin", question: "Resumo" }
  }), env);
  assert.equal(local.status, 400);
});

test("pesquisa avisa quando Browser Run não foi configurado", async () => {
  const env = makeEnv();
  const cookie = await authenticatedCookie(env);
  const response = await worker.fetch(request("/api/research", {
    method: "POST",
    cookie,
    body: { url: "https://developers.cloudflare.com/workers/", question: "Quais são os limites?" }
  }), env);
  assert.equal(response.status, 503);
});

test("servidor estático aplica cabeçalhos de segurança", async () => {
  const env = makeEnv({
    ASSETS: {
      fetch: async () => new Response("<!doctype html><title>test</title>", {
        headers: { "Content-Type": "text/html" }
      })
    }
  });
  const response = await worker.fetch(request("/"), env);
  assert.equal(response.status, 200);
  assert.match(response.headers.get("Content-Security-Policy"), /default-src 'self'/);
  assert.equal(response.headers.get("X-Frame-Options"), "DENY");
});
