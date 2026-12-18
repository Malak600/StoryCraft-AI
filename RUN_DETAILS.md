# StoryCraft: run it on your computer

1. Unzip this folder anywhere. Python 3.10+ must be installed.
2. Double-click START_BACKEND.bat (first run installs what it needs, about a minute).
3. Open http://127.0.0.1:8000 in Chrome or Edge.
4. Click Settings and paste:
   - your ElevenLabs API key (voice, all languages)
   - your Cloudflare Account ID and an API token with the "Workers AI" permission (stories)
   then click Test connection.
5. Type an idea, choose length, language and voice, and click Generate story.

Keys are sent only to this local backend. They are not saved in any file unless you tick "Remember on this device".
Rotate any key you ever pasted into a chat.

Optional, for the "relevance to your idea" metric (large download): open a terminal in this folder and run
  .venv\Scripts\activate
  pip install sentence-transformers

New in this version:
- History: click "History" at the top left to open your old stories, like a chat history.
- Settings > "Listen to my voices and choose": hear every voice on your ElevenLabs account and assign them.
- Settings > Voice model: "Clearest" uses Eleven Multilingual v2 (steadier). "Expressive" uses Eleven v3 (emotions).

## New in this version
- Safety now checks your idea and the story for adult themes (romance, "18+", alcohol, violence) and asks the language model for a minimum age. Younger audiences are scored low when the content needs an older reader.
- Long stories are planned first and written part by part, repeated sentences are removed automatically, and the model uses repetition penalties.
- The story report now works in every language (length, repetition, sentence length, language-model relevance score, age-based safety). Grade-level formulas stay English-only.
- Voice requests are limited to 2 at a time and retried when ElevenLabs says 'too many requests' (429), so the voice no longer drops to the poor browser voice.
- Stories are written in English first, then translated sentence by sentence (clearer plot in every language). The LoRA/QLoRA report is always calculated on the English version.
- Soft background music (made in the browser, no key needed) plays under the voice. Use the Music button and slider next to the player.
- Stories are planned first (one chain of events, a funny and a sweet moment, a moral), written section by section from the plan, checked by an editor pass, and always end with 'Moral: ...'.
- New look: night reading nook with rain that changes with the tone, lamp-lit reading highlight, and a night/morning theme button.
- Arabic: the AI model cannot write long, coherent Arabic, so Arabic stories come from the reviewed library in `story_bank.json` (26 stories written and read by hand, each with a beginning, middle, end, a funny moment and a moral). The best match for your idea is chosen, with no AI call, so it is instant. Set `ARABIC_MODE=hybrid` to generate when nothing matches, or `generate` to always generate (not recommended).
- Audience is chosen BEFORE generation (young children, children, preteens, teens, adults). The writer, the plan and the editor all get the audience's style rules; Arabic library stories are only used for the two youngest audiences.
- Length: the writer aims each section at the words still missing, then adds middle paragraphs (up to 3 extra calls) until the story is within about 8% of the request. Length error = |words − asked| ÷ asked, measured on the story you actually see. The LoRA/QLoRA columns are averages over the 50 test stories with a 300-word target, not this story.
- Topic: a language-model editor scores how well the story stays on your idea (1–5); below 4 it is rejected. A replacement story is only shown if it really matches the idea; otherwise you get a clear message, not an off-topic story.
- Other languages: the English story is translated paragraph by paragraph with Gemma 3 (trained on 140 languages). Looping or wrong-size translations are rejected and redone, with the sentence translator as backup.

## Quality gate and verified stories (new)
- Every story is checked before it is shown: no repeated sentences or phrases, enough different words, each paragraph moves forward, 4+ paragraphs, ends with a moral, the right script (Arabic stays Arabic), same structure and length as the English original, character names spelled the same every time, plus an editor and a native-speaker check by the language model.
- A story that fails is regenerated once. If it fails again, it is replaced by a verified story from `story_bank.json` (26 original stories in Arabic and English, each with a beginning, middle, end, a funny moment and a moral). The page says clearly when this happens and why.
- Test without any key:  `python tests/test_arabic_quality.py` and `python tests/test_pipeline_mock.py`
- Test with the real service (asks for your Cloudflare keys, saves nothing): double-click `SELFTEST_ARABIC.bat`. It generates 8 Arabic stories and shows which passed and which were replaced.

## Show all history (new)
- "Show all history" next to the History button (and inside the History drawer) opens your complete list with search, a language filter, sorting, Open and Delete. Up to 2000 stories are kept in this browser.


## LoRA vs QLoRA with your own idea (live)
The two fine-tuned models need a GPU, so they run on the free Colab GPU:
1. Open `StoryCraft_Model_Server_Colab.ipynb` in Colab (T4 GPU) and run its cells in order. You need `adapter_lora` and `adapter_qlora` (backed up in Drive/storycraft, or trained again with the comparison notebook).
2. The last cell prints a MODEL SERVER ADDRESS and a KEY. Paste both in StoryCraft: gear icon, Settings, Model server. Keep the Colab cell running.
3. In the LoRA vs QLoRA tab type an idea and a word limit and press "Write with LoRA and QLoRA". The tabs show the LoRA story, the QLoRA story, and which model is better (backend: `compare_api.py`, test: `tests/test_compare.py`).
Without the server the tab shows the closest of the 50 saved test stories and says so.

## Pictures for the story (new)

The **Illustrate this story** button (under the player) draws one picture for each part of the story with the free FLUX.1 schnell model on
Cloudflare (the same Account ID and API token as the story, nothing else to set up).

- `POST /illustrate/plan` writes one picture description per part (the language model, in English, any story language).
- `POST /illustrate/image` draws one picture (about 5 to 15 seconds, so no timeout problem).
- While the story is read aloud, the picture changes when the reading reaches the next part, with a slow zoom and pan. Press a small
  picture to jump to that part. **Slideshow** plays the pictures without sound.
- Pictures are saved in the browser (IndexedDB), so they come back when you open the story again. They are not part of the history export.
- The free allowance is shared with the stories (10,000 "neurons" a day, resets at 03:00 Istanbul time). Four pictures use only a small part of it.
- Safety: every description is checked with the same word rules as the story, and every prompt asks for no text and a gentle mood.

Test: `python tests/test_illustrate.py`

**Picture view (new):** after the pictures are drawn, the button **Open picture view** opens a large reading screen: the picture on one side and the
words being read on the other (the sentence and word that are spoken are highlighted). **Swap sides** moves the picture to the other side (the choice
is remembered; Arabic and other right-to-left stories start with the picture on the left), **A-/A+** change the text size, and the square button
goes full screen. The picture and the text follow the narration part by part. Click a small picture to jump to that part, or a sentence to start there.

## Story logic score (new)
The Compare tab now has a row **"Story logic %"** for LoRA, QLoRA and Llama. An AI judge (Llama through Cloudflare) reads the story,
counts logic problems (contradictions, events that do not follow, things that appear for no reason, impossible things, a wrong ending)
and gives a score. Every problem takes 8 points off, so the score cannot be generous. It is an AI judge's estimate, not an exact measure.
Tested in `tests/test_logic.py`. It uses one extra Cloudflare call per story.

## Parent lock (new)
Settings -> "Parent lock": a parent sets a 4-digit PIN and the highest audience a child may pick (default Children 6-9).
Higher audiences show a lock sign; choosing one asks for the PIN and then opens "parent mode" for 10 minutes ("Lock again" ends it).
Generating with a locked audience is refused and the audience is set back. Wiping the settings also needs the PIN.
The PIN is stored only as a salted hash in this browser. Limit: another browser or cleared site data removes the lock, so a parent account on a server is future work.
Refusal messages now say "ask a parent" instead of "try an older audience".

If a parent forgets the PIN: open the site, press F12, Console, type `localStorage.removeItem("sc_lock")` and reload (or clear the site data in the browser). The PIN box is a plain text box shown as dots, so the browser's password manager cannot fill a saved password into it.

## Video clips (new, free Pexels key)
Settings -> "Pexels key for video clips". Get a free key at pexels.com/api (limits: 200 requests an hour, 20,000 a month).
In the story card, "🎬 Add video clips" asks `POST /video/search`: Llama (one short request for all parts) picks 2-3 English search words per part,
Pexels returns a real stock clip (4-40 seconds, at most 1280 pixels wide). The clips play silently in a loop in the picture area and in the picture view
and change with the part being read. The credit "Video by <name> on Pexels" is shown under each clip.
These are real recorded clips, not AI animation (AI video generation is paid everywhere). Pexels has no children's filter, so a parent should look at the clips.
Search words go through the same blocked-word check as the story. Tests: `tests/test_video.py`.

## Themes (new)
The header has a "Look and feel" list: Night, Morning, Magic book, Cartoon, Pastel, Clean. The choice is saved in this browser.
Every theme was checked for readable text (contrast) by `t_theme.py`. The interface text stays in English.
