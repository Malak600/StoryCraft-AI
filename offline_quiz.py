"""Questions and riddles made without AI, from a fixed list of story things.
Used when Cloudflare's free daily allowance is used up, so the end-of-story quiz still works (for example in a live demo)."""
import random
import re
from collections import Counter

EN = {  # thing: riddle clues (no name in them)
    "cat": "I have soft fur and whiskers, and I say meow.", "dog": "I wag my tail, I bark, and I love to fetch.",
    "rabbit": "I have long ears and I hop. I love carrots.", "owl": "I stay awake at night and I say hoo-hoo.",
    "key": "I am small and made of metal. I open locks.", "tree": "I have a trunk, branches and green leaves.",
    "moon": "I shine in the sky at night and change my shape.", "star": "I twinkle in the night sky.",
    "ball": "I am round. You can throw me, kick me and bounce me.", "bird": "I have feathers and wings, and I sing.",
    "dragon": "I am big, I have wings, and I can breathe fire.", "fox": "I am a clever animal with a bushy orange tail.",
    "bear": "I am big and furry, and I sleep all winter.", "fish": "I live in water and swim with my fins.",
    "sun": "I am hot and bright, and I light up the day.", "flower": "I grow in the garden and I smell sweet.",
    "book": "I have pages full of words and stories.", "boat": "I float on water and carry people across it.",
    "castle": "I am a big stone house with towers, where kings live.", "river": "I am water that flows and never stops.",
    "map": "I show you the way to places.", "robot": "I am made of metal and I can move and talk.",
    "rain": "I fall from the clouds in drops.", "cake": "I am sweet, and you eat me at a birthday party.",
    "mouse": "I am tiny with a long tail, and I love cheese.", "frog": "I am green, I jump, and I say ribbit.",
    "turtle": "I am slow and I carry my house on my back.", "butterfly": "I have colourful wings and I was once a caterpillar.",
    "rainbow": "I have seven colours and I come after the rain.", "garden": "Flowers and vegetables grow in me.",
}
AR = {
    "قطة": "عندي فرو ناعم وشوارب، وأقول مياو.", "كلب": "أهزّ ذيلي وأنبح وأحب اللعب.", "أرنب": "أذناي طويلتان وأقفز، وأحب الجزر.",
    "بومة": "أسهر في الليل وأقول هو هو.", "مفتاح": "أنا صغير من المعدن، وأفتح الأقفال.", "شجرة": "عندي جذع وأغصان وأوراق خضراء.",
    "قمر": "أضيء السماء في الليل ويتغيّر شكلي.", "نجمة": "ألمع في سماء الليل.", "كرة": "أنا مستديرة، تركلني وترميني.",
    "عصفور": "عندي ريش وجناحان، وأغرّد.", "تنين": "أنا كبير ولي جناحان، وأنفث النار.", "ثعلب": "أنا حيوان ذكي بذيل كثيف.",
    "دب": "أنا كبير وفروي كثيف، وأنام طوال الشتاء.", "سمكة": "أعيش في الماء وأسبح بزعانفي.", "شمس": "أنا حارّة ومضيئة، وأنير النهار.",
    "زهرة": "أنمو في الحديقة ورائحتي جميلة.", "كتاب": "فيّ صفحات مليئة بالكلمات والقصص.", "قارب": "أطفو على الماء وأحمل الناس.",
    "قلعة": "أنا بيت كبير من الحجر له أبراج.", "بحر": "أنا ماء كثير مالح وفيّ أمواج.", "مطر": "أنزل من الغيوم قطرات.",
    "حديقة": "تنمو فيّ الأزهار والخضروات.", "فراشة": "لي جناحان ملوّنان، وكنت يومًا يرقة.", "سلحفاة": "أمشي ببطء وأحمل بيتي على ظهري.",
}
NOT_NAMES = {"The", "A", "An", "One", "Once", "Then", "But", "And", "She", "He", "They", "It", "When", "After", "Every", "In", "On",
             "At", "Suddenly", "Finally", "Soon", "Today", "That", "This", "There", "What", "Why", "How", "Where", "I", "We", "You",
             "Mom", "Dad", "Mama", "Papa", "Grandma", "Grandpa", "Yes", "No", "Oh", "Wow", "Hello", "Look", "Let", "So", "As", "If",
             "With", "From", "All", "Some", "Her", "His", "Their", "Our", "My", "Your", "Together", "Later", "Now", "Just", "Even"}
SPARE_NAMES = ["Tom", "Lily", "Sam", "Nora", "Leo", "Maya", "Ben", "Zara"]


def _strip_ar(t):
    return re.sub(r"[ً-ْـ]", "", t)


def make(story, mode="quiz", language="en", n=3):
    ar = (language or "en").startswith("ar")
    bank = AR if ar else EN
    text = _strip_ar(story) if ar else story.lower()
    found = [w for w in bank if (w in text if ar else re.search(r"\b" + w + r"s?\b", text))]
    random.shuffle(found)
    others = lambda right, k=2: random.sample([w for w in bank if w != right and w not in found] or [w for w in bank if w != right], k)
    qs = []
    if mode == "riddle":
        for w in found[:n]:
            qs.append({"q": (bank[w] + " من أنا؟") if ar else bank[w] + " What am I?", "a": w if ar else "The " + w,
                       "choices": [w if ar else "The " + w] + [o if ar else "The " + o for o in others(w)]})
        return qs
    if not ar:   # who is the story about: the name that comes up most, not counting sentence openers
        names = Counter(m for m in re.findall(r"(?<![.!?\"“]\s)(?<!^)\b([A-Z][a-z]{2,})\b", story) if m not in NOT_NAMES)
        if names:
            hero = names.most_common(1)[0][0]
            rest = [x for x, _ in names.most_common(6)[1:]][:2]
            rest += [x for x in SPARE_NAMES if x != hero and x not in rest][:2 - len(rest)]
            qs.append({"q": "Who is the story about?", "a": hero, "choices": [hero] + rest})
    for w in found[:n - len(qs)]:
        a = w if ar else "the " + w
        qs.append({"q": "أيّ من هذه جاء في القصة؟" if ar else "Which of these was in the story?", "a": a,
                   "choices": [a] + [(o if ar else "the " + o) for o in others(w)]})
    return qs
