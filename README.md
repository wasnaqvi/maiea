<img width="434" height="363" alt="logo_no_background (1)" src="https://github.com/user-attachments/assets/0e6f11dd-0f08-4200-a8de-5823a97c7fdd" />

# ASTER

*Agentic Science Toolkit for Exoplanet Research*

ASTER is an assistant you can talk to about exoplanets. Ask for a planet's
parameters, the JWST observations of it, a forward model or a retrieval, and it
picks the tool for the job and does the work in `workspace/`, where you can
read over its shoulder.

It is not an oracle. ASTER runs real codes (TauREx, juliet, exoTEDRF), so it is
exactly as right as they are, and as the planet name you gave it. Check the
numbers. ASTER would.

## Getting it running

```bash
git clone https://github.com/wasnaqvi/maiea.git
cd maiea
pip install -r requirements.txt
python download_linelists.py    # opacities for TauREx; once, and it takes a while
python run_aster.py             # then open http://localhost:8000
```

## Choosing a model

ASTER talks to OpenAI (`gpt-4.1-mini`) unless told otherwise. It needs one
line in a `.env` file next to `run_aster.py`:

```bash
OPENAI_API_KEY=your_openai_api_key_here
```

Groq and a local Ollama work too. Small local models tend to reach for the
wrong tool and make up its arguments, so be patient with them.

```bash
ASTER_LLM_PROVIDER=groq          # or ollama
GROQ_API_KEY=your_groq_api_key_here
# ASTER_LLM_MODEL=...            # defaults: openai/gpt-oss-120b, llama3.2:latest
# OLLAMA_HOST=http://localhost:11434
```

## The quieter half

ASTER began as [emipanek/aster](https://github.com/emipanek/aster). This copy
grew a second, quieter half: Patchwork, which turns raw JWST NIRSpec/G395H time
series of sub-Neptunes into transmission spectra. It lives on a cluster rather
than a laptop, and its runbook is
[`scripts/patchwork/CAMPAIGN.md`](scripts/patchwork/CAMPAIGN.md).

ASTER will also, if you ask, email you on the day a JWST observation goes
public. It never emails you on its own.

## If it helped

Please cite ASTER, and the framework it stands on:

- [ASTER: Agentic Science Toolkit for Exoplanet Research (Panek et al., 2026)](https://arxiv.org/abs/2603.26953)

```bibtex
@misc{panek2026asteragenticscience,
      title={ASTER -- Agentic Science Toolkit for Exoplanet Research}, 
      author={Emilie Panek and Alexander Roman and Gaurav Shukla and Leonardo Pagliaro and Katia Matcheva and Konstantin Matchev},
      year={2026},
      eprint={2603.26953},
      archivePrefix={arXiv},
      primaryClass={astro-ph.EP},
      url={https://arxiv.org/abs/2603.26953}, 
}
```
- [Orchestral AI: A Framework for Agent Orchestration (Roman & Roman, 2026)](https://arxiv.org/abs/2601.02577)

```bibtex
@misc{roman2026orchestralaiframeworkagent,
      title={Orchestral AI: A Framework for Agent Orchestration}, 
      author={Alexander Roman and Jacob Roman},
      year={2026},
      eprint={2601.02577},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2601.02577}, 
}
```

Orchestral has other lives in science, too:

- [HEPTAPOD: Orchestrating High Energy Physics Workflows Towards Autonomous Agency (Menzo et al., 2025)](https://arxiv.org/abs/2512.15867)
- [Agentic Diagrammatica: Towards Autonomous Symbolic Computation in High Energy Physics (Menzo et al., 2026)](https://arxiv.org/abs/2603.26990)
- [AI Agents for Variational Quantum Circuit Design (Knipfer et al., 2026)](https://arxiv.org/abs/2602.19387)
