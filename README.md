# StoryCraft AI

### Audience-Aware Story Generation AI with Fine-Tuned Language, Speech & Safety

Graduation project, Department of Computer Engineering, İstanbul Kültür University (2026)

**Students:** Malak Alfakavi (2200002701) · Raghd Alfakavi (2200002698)
**Supervisor:** Assist. Prof. Dr. Wisam ELMASRY

![StoryCraft](01_intro.jpg)

---

## About the project

StoryCraft AI writes stories for children from a short idea. The story fits the age of the reader, is checked for safety, and is read aloud with a different voice for each character.

The research question is how two ways of fine-tuning a language model compare: **LoRA** and **QLoRA**. We fine-tuned Qwen2.5-3B-Instruct with both methods and compared them on 50 test stories.

## Main features

- **Story for an age group:** the user chooses the audience before writing. An age fit score checks sentence length, easy words, grade level, long words and content.
- **Safety:** word rules, an AI safety check, and a parent corner with a PIN and parental approval.
- **Voices and emotions:** narrator, child, grandmother, grandfather and villain voices. Each sentence gets an emotion.
- **Sound effects:** 30 effects, such as thunder, a door or laughter. Scary sounds play only in horror and spooky stories.
- **16 languages**, including English, Arabic and Turkish.
- **Pictures** for each page, a book view, a quiz after the story, and a story library.
- **Privacy:** no database and no account. Everything stays on the family's computer.

## Screenshots

| Write a new story | Story library |
|---|---|
| ![](02_new_story.jpg) | ![](03_library.jpg) |

| Book view | Age fit report |
|---|---|
| ![](04_book.jpg) | ![](05_age_fit.jpg) |

| Quiz | Parent corner |
|---|---|
| ![](06_quiz.jpg) | ![](07_parent_corner.jpg) |

## System architecture

![Architecture](architecture.jpg)

## Results: LoRA vs QLoRA

| Measure | LoRA | QLoRA |
|---|---|---|
| Peak training memory (GB) | 12.2 | 5.3 |
| Generation memory (GB) | 5.8 | 2.0 |
| Batch throughput (tokens/s) | 78.6 | 48.3 |
| Mean age fit, ages 6–9 (%) | 83.7 | 77.3 |
| "Great fit" stories, ages 6–9 (of 50) | 22 | 13 |

![Cost](cost_chart.jpg)
![Age fit](age_fit_chart.jpg)

**Safety test:** precision 0.95, recall 0.82.

**Conclusion:** QLoRA uses much less memory. LoRA is faster and writes stories that fit young children better. We recommend LoRA when memory allows.

## Documents

- [Capstone report (PDF)](StoryCraft_Capstone_Report.pdf)
- [IEEE paper (PDF)](StoryCraft_IEEE_Paper.pdf)
- [Presentation (PowerPoint)](StoryCraft_Presentation.pptx)

## How to run

1. Install Python 3.10 or newer.
2. Download this repository and double-click `START_BACKEND.bat`. The first run installs what it needs, which takes about a minute.
3. Open http://127.0.0.1:8000 in Chrome or Edge.
4. Open **Settings** and add your own Cloudflare Workers AI key (stories and pictures). An ElevenLabs key is optional; without it, a free voice is used.
5. Type an idea, choose the audience, language and story type, then click **Generate story**.

Keys are saved only on your own computer, outside the project folder. They are never uploaded.

More technical details are in [RUN_DETAILS.md](RUN_DETAILS.md).
