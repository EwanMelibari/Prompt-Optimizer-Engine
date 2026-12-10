# Prompt-Optimizer-Engine

## Status : Under construction
### Generation pipeline implemented (intent → requirement analysis → 3 strategy alternatives → validation), local Ollama runtime (`qwen3.5:4b`) wired. See `fastapi-poe/README.md` for setup and `imp_documentation/LLM_Generation_Pipeline_Doc.md` for the LLM-layer design.

## What is Prompt-Optimizer-Engine?
> Prompt-Optimizer-Engine is an adaptive, real-time prompt enhancement engine designed to help users construct clearer, more effective AI prompts.
> 
> It analyzes user intent, identifies missing requirements and potential ambiguities, and provides contextual suggestions to improve prompt quality as the user writes.

## Target Features:
- **Real-time Prompt Analysis:** Analyze prompt clarity, structure, and completeness while the user writes.
- **Intent Recognition:** Identify the user's underlying goal and intended outcome.
- **Contextual Suggestions:** Provide adaptive suggestions based on the current prompt context.
- **Requirement Detection:** Identify missing details, ambiguous instructions, and potential constraints.
- **Prompt Enhancement:** Generate multiple optimized prompt alternatives using different enhancement strategies.
  
---

Read the full [Requirements Documentation](https://github.com/EwanMelibari/Prompt-Optimizer/blob/main/Documentation.md) for detailed specifications 
