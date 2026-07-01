"""
Classificação semântica de repositórios MDE via LLMs.

Pipeline único com providers plugáveis (Ollama, Gemini, Groq).
Cada modelo é executado N_RUNS vezes para capturar variabilidade
estocástica (Ouyang et al., 2024).

Para rodar as APIs:
    pip install requests google-genai
    export GITHUB_TOKEN=...
    export GEMINI_API_KEY=...
    export GROQ_API_KEY=...
    Comente as entradas "ollama" na lista MODELS abaixo.
    python classify.py
"""

from __future__ import annotations

import base64
import json
import logging
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse
import threading
from collections import deque

import requests

# --- Configuration ---------------------------------------------------------

GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

INPUT_FILE = Path("analyzed_repos.json")
OUTPUT_DIR = Path("results")
CACHE_DIR = Path("readme_cache")

# Each entry: (provider, model_id, display_name)
MODELS: list[tuple[str, str, str]] = [
    ("ollama", "mistral:latest",       "mistral-7b"),
    ("ollama", "llama3.2:3b",          "llama-3.2-3b"),
    ("gemini", "gemini-3.1-flash-lite", "gemini-3.1-flash-lite"),
    ("groq", "llama-3.3-70b-versatile", "groq-llama-3.3-70b-versatile"),
]

N_RUNS = 1
README_CHAR_LIMIT = 30_000
REQUEST_DELAY_SECONDS = 1.0

OUTPUT_DIR.mkdir(exist_ok=True)
CACHE_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)


# --- Prompt ----------------------------------------------------------------

CLASSIFICATION_PROMPT = """
You are an MDE (Model-Driven Engineering) expert.
Classify the repository described in the README below.

Choose EXACTLY ONE artifact_type from this list:
- dsl       : defines or implements a NEW language (its own grammar AND
              its own tooling/editor/generator). Xtext, MPS, Langium
              projects, or ANTLR grammars shipped with editors/validators/
              generators for the defined language.
- metamodelo: defines abstract data structures or metamodels (Ecore, EMF,
              UML profiles).
- parser    : grammar-only, no language tooling, no multi-target
              generation, no editor.
- tutorial  : teaching material, demos, quickstarts, coursework.
- libraries : reusable runtime, plugin, API, or framework that supports
              language engineering but does not define a language itself.
- outro     : clearly unrelated to MDE or language engineering, OR an
              auxiliary tool (build plugin, test runner, IDE adapter)
              that supports language tooling without being a language
              engineering artifact itself.

PRIORITY RULES (use the first that matches):
1. Defines a metamodel or Ecore model -> metamodelo
2. Defines a NEW language with grammar AND generates editors/validators/
   code for it -> dsl
3. Grammar-only with no generation beyond parsing -> parser
4. Teaching/demo material -> tutorial
5. Reusable library/runtime supporting language engineering -> libraries
6. Otherwise -> outro

EXAMPLES:
"Xtext DSL for robotics with code generator"        -> dsl
"ANTLR4 .g4 grammar for SQL dialects"               -> parser
"Langium language with LSP server generated"        -> dsl
"learn ANTLR in 10 steps"                           -> tutorial
"ANTLR4 runtime for Dart"                           -> libraries
"EMF/Ecore metamodel for UML state machines"        -> metamodelo
"MPS plugin defining a new language for IoT"        -> dsl
"formatter for .g4 files"                           -> libraries
"Maven plugin for testing ANTLR grammars"           -> outro
"Bazel build rules for ANTLR"                       -> outro
"generic web app using ANTLR internally"            -> outro

Return ONLY valid JSON, no explanation outside the JSON:

{
  "domain": "Transformation | Syntax | Validation | Parsing | Metamodeling | Language Engineering | Other",
  "purpose": "one sentence describing what the repository does",
  "artifact_type": "EXACTLY one of the six categories above",
  "justification": "one sentence quoting or paraphrasing the README (max 25 words)"
}

--- README ---
"""
# --- Rate Limiter ----------------------------------------------------------


class RateLimiter:
    def __init__(self, max_calls, period):
        self.max_calls = max_calls
        self.period = period
        self.calls = deque()
        self.lock = threading.Lock()

    def wait(self):
        while True:
            with self.lock:
                now = time.time()

                while self.calls and now - self.calls[0] >= self.period:
                    self.calls.popleft()

                if len(self.calls) < self.max_calls:
                    self.calls.append(now)
                    return

                sleep_time = self.period - (now - self.calls[0])

            time.sleep(sleep_time)

# Limites de requisição

gemini_limiter = RateLimiter(15, 65)

groq_limiter = RateLimiter(2, 30)

# --- Provider abstraction --------------------------------------------------

class LLMProvider(ABC):
    """Abstract interface for any model backend."""

    def __init__(self, model_id: str):
        self.model_id = model_id

    @abstractmethod
    def infer(self, prompt: str) -> str:
        """Return raw text completion. Raise on failure."""

class OllamaProvider(LLMProvider):
    def __init__(self, model_id: str):
        super().__init__(model_id)
        import ollama
        self._client = ollama

    def infer(self, prompt: str) -> str:
        response = self._client.chat(
            model=self.model_id,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0.0},
            format="json",
        )
        return response["message"]["content"]

class GeminiProvider(LLMProvider):
    def __init__(self, model_id: str):
        super().__init__(model_id)
        if not GEMINI_API_KEY:
            raise RuntimeError("GEMINI_API_KEY not set")
        from google import genai
        self._client = genai.Client(api_key=GEMINI_API_KEY)

    def infer(self, prompt: str) -> str:
        gemini_limiter.wait()

        response = self._client.models.generate_content(
            model=self.model_id,
            contents=prompt,
        )
        return response.text

class GroqProvider(LLMProvider):
    """Groq exposes an OpenAI-compatible endpoint."""

    def __init__(self, model_id: str):
        super().__init__(model_id)
        if not GROQ_API_KEY:
            raise RuntimeError("GROQ_API_KEY not set")
        self._endpoint = "https://api.groq.com/openai/v1/chat/completions"
        self._headers = {
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type": "application/json",
        }

    def infer(self, prompt: str) -> str:
        groq_limiter.wait()

        payload = {
            "model": self.model_id,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
        }
        r = requests.post(
            self._endpoint, headers=self._headers, json=payload, timeout=60
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]


def make_provider(provider: str, model_id: str) -> LLMProvider:
    if provider == "ollama":
        return OllamaProvider(model_id)
    if provider == "gemini":
        return GeminiProvider(model_id)
    if provider == "groq":
        return GroqProvider(model_id)
    raise ValueError(f"Unknown provider: {provider}")


# --- Data structures ------------------------------------------------------

@dataclass
class Classification:
    repo_url: str
    provider: str
    model: str
    run: int
    raw_output: Optional[str]
    parsed: Optional[dict]
    error: Optional[str]
    elapsed_seconds: float


# --- GitHub fetching -------------------------------------------------------

def extract_repo_info(url: str) -> tuple[str, str]:
    path = urlparse(url).path.strip("/")
    parts = path.split("/")
    if len(parts) < 2:
        raise ValueError(f"Invalid GitHub URL: {url}")
    return parts[0], parts[1]


def fetch_readme(repo_url: str) -> Optional[str]:
    """Fetch README with disk-based caching to avoid re-fetching across runs."""
    owner, repo = extract_repo_info(repo_url)
    cache_path = CACHE_DIR / f"{owner}__{repo}.md"

    if cache_path.exists():
        return cache_path.read_text(encoding="utf-8")

    api_url = f"https://api.github.com/repos/{owner}/{repo}/readme"
    headers = {"Authorization": f"token {GITHUB_TOKEN}"} if GITHUB_TOKEN else {}

    response = requests.get(api_url, headers=headers, timeout=30)
    time.sleep(REQUEST_DELAY_SECONDS)

    if response.status_code == 200:
        content = base64.b64decode(response.json()["content"]).decode("utf-8")
        cache_path.write_text(content, encoding="utf-8")
        return content
    if response.status_code == 404:
        log.warning("README not found for %s", repo_url)
        return None
    raise RuntimeError(f"GitHub API error {response.status_code} for {repo_url}")


# --- Output parsing --------------------------------------------------------

def parse_llm_output(raw: str) -> Optional[dict]:
    """LLMs sometimes wrap JSON in markdown fences or add commentary."""
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("```")[1]
        if cleaned.startswith("json"):
            cleaned = cleaned[4:]
        cleaned = cleaned.strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1:
            try:
                return json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError:
                return None
        return None


# --- Classification --------------------------------------------------------

def classify(
    repo_url: str,
    provider_name: str,
    provider: LLMProvider,
    display_name: str,
    run: int,
) -> Classification:
    start = time.time()

    try:
        readme = fetch_readme(repo_url)
    except Exception as e:
        return Classification(
            repo_url=repo_url, provider=provider_name, model=display_name,
            run=run, raw_output=None, parsed=None,
            error=f"fetch_error: {e}",
            elapsed_seconds=time.time() - start,
        )

    if readme is None:
        return Classification(
            repo_url=repo_url, provider=provider_name, model=display_name,
            run=run, raw_output=None, parsed=None,
            error="readme_not_found",
            elapsed_seconds=time.time() - start,
        )

    prompt = CLASSIFICATION_PROMPT + readme[:README_CHAR_LIMIT]

    try:
        raw = provider.infer(prompt)
    except Exception as e:
        return Classification(
            repo_url=repo_url, provider=provider_name, model=display_name,
            run=run, raw_output=None, parsed=None,
            error=f"inference_error: {e}",
            elapsed_seconds=time.time() - start,
        )

    parsed = parse_llm_output(raw)
    return Classification(
        repo_url=repo_url, provider=provider_name, model=display_name,
        run=run, raw_output=raw, parsed=parsed,
        error=None if parsed else "json_parse_error",
        elapsed_seconds=time.time() - start,
    )


# --- Pipeline orchestration ------------------------------------------------

def output_path(display_name: str, run: int) -> Path:
    return OUTPUT_DIR / f"{display_name}__run{run}.jsonl"


def already_classified(path: Path) -> set[str]:
    """Resume support: skip URLs already present in the output file."""
    if not path.exists():
        return set()
    urls = set()
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                urls.add(json.loads(line)["repo_url"])
            except (json.JSONDecodeError, KeyError):
                continue
    return urls



def run_model(provider_name: str, model_id: str, display_name: str, repos: list[dict]) -> None:
    try:
        provider = make_provider(provider_name, model_id)
    except Exception as e:
        log.error("Skipping %s/%s: %s", provider_name, model_id, e)
        return

    for run in range(1, N_RUNS + 1):
        out_path = output_path(display_name, run)
        done = already_classified(out_path)
        log.info(
            "Model=%s (%s) run=%d — %d done, %d to go",
            display_name, provider_name, run,
            len(done), len(repos) - len(done),
        )

        with out_path.open("a", encoding="utf-8") as f:
            for i, repo in enumerate(repos, 1):
                url = repo["url"]
                if url in done:
                    continue
                result = classify(url, provider_name, provider, display_name, run)

                # Se o modelo atingiu o limite, encerra apenas esta thread
                if result.error:
                    erro = result.error.lower()

                    if any(x in erro for x in (
                        "429",
                        "quota",
                        "resource_exhausted",
                        "too many requests",
                    )):
                        log.error(
                            "%s atingiu o limite da API. Encerrando este modelo.",
                            display_name,
                        )
                        return
                
                f.write(json.dumps(asdict(result), ensure_ascii=False) + "\n")
                f.flush()
                if i % 25 == 0:
                    log.info("  [%s r%d] %d/%d", display_name, run, i, len(repos))
        log.info("Finished %s run %d → %s", display_name, run, out_path)


def run_pipeline() -> None:
    with INPUT_FILE.open() as f:
        repos = json.load(f)

    log.info("Loaded %d repositories", len(repos))

    with ThreadPoolExecutor(max_workers=len(MODELS)) as executor:
        futures = [
            executor.submit(run_model, provider_name, model_id, display_name, repos)
            for provider_name, model_id, display_name in MODELS
        ]
        for future in futures:
            future.result()


if __name__ == "__main__":
    run_pipeline()