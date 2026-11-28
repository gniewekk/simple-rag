---
trigger: always_on
---

# Do Not Read `.env` Files

Agents MUST NEVER read, inspect, search, or print `.env` files or their contents:

- Do NOT open or read `.env` or any environment-specific variant (e.g. `.env.local`, `.env.development`, `.env.production`, `.env.*`) with any file-reading or search tool.
- Do NOT inspect `.env` indirectly via terminal commands (e.g. `cat`, `head`, `tail`, `less`, `grep`, `rg`, `sed`, `awk`, or scripts that read `.env`) and do NOT dump secret environment variables (e.g. `env`, `printenv`, `echo $LLM_API_KEY`).
- Non-secret templates such as `.env.example` or `.env.template` are allowed.
- When you need to know which environment variables exist or how configuration works, check `simple_rag/config.py`, `README.md`, or `.env.example`, or ask the user directly.
