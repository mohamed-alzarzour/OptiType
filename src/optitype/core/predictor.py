"""
Offline Word Prediction & Autocomplete Engine — OptiType v8.0
=============================================================
Fast, zero-dependency, 100% offline frequency-ranked word predictor
supporting both English and Turkish with session-level adaptive learning.
"""

from __future__ import annotations

from collections import Counter

# Top everyday & assistive-communication words (ordered roughly by frequency)
_EN_WORDS: list[str] = [
    "the", "be", "to", "of", "and", "a", "in", "that", "have", "i", "it", "for", "not", "on",
    "with", "he", "as", "you", "do", "at", "this", "but", "his", "by", "from", "they", "we",
    "say", "her", "she", "or", "an", "will", "my", "one", "all", "would", "there", "their",
    "what", "so", "up", "out", "if", "about", "who", "get", "which", "go", "me", "when", "make",
    "can", "like", "time", "no", "just", "him", "know", "take", "people", "into", "year", "your",
    "good", "some", "could", "them", "see", "other", "than", "then", "now", "look", "only",
    "come", "its", "over", "think", "also", "back", "after", "use", "two", "how", "our", "work",
    "first", "well", "way", "even", "new", "want", "because", "any", "these", "give", "day",
    "most", "us", "hello", "hi", "hey", "please", "thank", "thanks", "yes", "okay", "ok", "sorry",
    "help", "need", "water", "food", "tired", "cold", "hot", "pain", "call", "home", "here",
    "today", "tomorrow", "morning", "night", "good", "great", "fine", "happy", "love", "friend",
    "family", "doctor", "medicine", "sleep", "rest", "open", "close", "stop", "start", "wait",
    "more", "less", "again", "right", "left", "down", "next", "before", "where", "why", "very",
    "much", "many", "really", "sure", "maybe", "always", "never", "sometimes", "still", "already",
    "email", "message", "phone", "computer", "screen", "camera", "typing", "eyes", "optitype",
    "project", "system", "model", "data", "training", "accuracy", "window", "music", "video",
    "read", "write", "send", "check", "ask", "tell", "feel", "feeling", "better", "worse",
    "hungry", "thirsty", "ready", "done", "finish", "finished", "working", "going", "coming",
    "doing", "thinking", "looking", "trying", "using", "learning", "building", "testing",
    "something", "nothing", "everything", "someone", "everyone", "anything", "anyone",
    "world", "life", "hand", "part", "place", "case", "week", "company", "number", "group",
    "problem", "fact", "point", "question", "answer", "name", "room", "house", "car", "book",
    "word", "letter", "sentence", "text", "language", "english", "turkish", "welcome", "goodbye",
    "bye", "see", "soon", "later", "minutes", "hours", "seconds", "happy", "awesome", "amazing",
    "perfect", "wonderful", "beautiful", "important", "different", "possible", "available",
    "understand", "remember", "believe", "agree", "hope", "wish", "mean", "show", "hear",
    "play", "run", "move", "live", "bring", "happen", "provide", "sit", "stand", "lose", "pay",
    "meet", "include", "continue", "set", "learn", "change", "lead", "watch", "follow", "create",
    "speak", "allow", "add", "spend", "grow", "walk", "win", "offer", "consider", "appear",
    "buy", "serve", "expect", "build", "stay", "fall", "cut", "reach", "remain", "suggest",
    "raise", "pass", "sell", "require", "report", "decide", "pull", "break", "explain",
    "please", "excuse", "pardon", "congratulations", "birthday", "coffee", "tea", "breakfast",
    "lunch", "dinner", "weather", "sunny", "rain", "light", "dark", "loud", "quiet", "fast",
    "slow", "easy", "hard", "simple", "clean", "clear", "free", "full", "empty", "long", "short",
    "high", "low", "big", "small", "large", "little", "old", "young", "early", "late",
]

_TR_WORDS: list[str] = [
    "bir", "ve", "bu", "da", "de", "için", "ile", "ne", "var", "ben", "sen", "o", "biz", "siz",
    "onlar", "ama", "çok", "daha", "en", "gibi", "kadar", "sonra", "önce", "her", "şey", "olan",
    "olarak", "mi", "mı", "mu", "mü", "evet", "hayır", "tamam", "lütfen", "teşekkür", "teşekkürler",
    "merhaba", "selam", "günaydın", "iyi", "akşamlar", "geceler", "nasılsın", "nasılsınız",
    "iyiyim", "sağol", "özür", "dilerim", "yardım", "lazım", "istiyorum", "istemiyorum", "su",
    "yemek", "çay", "kahve", "açım", "susadım", "yorgunum", "üşüdüm", "sıcak", "soğuk", "ağrı",
    "doktor", "ilaç", "uyku", "dinlenmek", "ev", "burada", "orada", "nerede", "neden", "nasıl",
    "zaman", "bugün", "yarın", "dün", "şimdi", "hemen", "biraz", "bekle", "dur", "başla", "aç",
    "kapat", "gel", "git", "bak", "gör", "söyle", "konuş", "yaz", "oku", "gönder", "ara", "telefon",
    "mesaj", "bilgisayar", "ekran", "kamera", "göz", "proje", "sistem", "model", "veri", "eğitim",
    "doğruluk", "hızlı", "yavaş", "kolay", "zor", "güzel", "harika", "mükemmel", "doğru", "yanlış",
    "büyük", "küçük", "yeni", "eski", "uzun", "kısa", "açık", "kapalı", "hazır", "bitti", "devam",
    "tekrar", "başka", "diğer", "aynı", "farklı", "önemli", "mutlu", "üzgün", "sevgi", "aile",
    "arkadaş", "anne", "baba", "kardeş", "okul", "üniversite", "mühendislik", "yazılım", "çalışma",
    "yapıyorum", "geliyorum", "gidiyorum", "biliyorum", "bilmiyorum", "anlıyorum", "anlamıyorum",
    "düşünüyorum", "seviyorum", "hoşça", "kal", "görüşürüz", "kendine", "bak", "tebrikler",
    "olur", "olmaz", "belki", "kesinlikle", "tabii", "elbette", "hiç", "asla", "hep", "bazen",
    "herkes", "kimse", "hiçbir", "birkaç", "bütün", "tüm", "sadece", "yalnızca", "artık", "hala",
    "çünkü", "eğer", "fakat", "ancak", "veya", "ya", "hem", "ise", "diye", "göre", "karşı",
    "üzere", "dolayı", "rağmen", "hakkında", "içinde", "üstünde", "altında", "yanında",
]

# High-frequency next-word bigrams for instant prediction right after space
_EN_NEXT: dict[str, list[str]] = {
    "i": ["am", "want", "need", "have", "think", "feel"],
    "hello": ["world", "everyone", "friend", "how", "there"],
    "thank": ["you", "everyone", "so"],
    "how": ["are", "is", "do", "can", "much"],
    "are": ["you", "we", "they"],
    "please": ["help", "wait", "call", "open", "close"],
    "good": ["morning", "night", "afternoon", "job", "idea"],
    "i'm": ["fine", "good", "tired", "ready", "here"],
    "want": ["to", "water", "help", "some"],
    "need": ["help", "water", "to", "rest"],
}

_TR_NEXT: dict[str, list[str]] = {
    "merhaba": ["nasılsın", "herkese", "dünya", "arkadaşlar"],
    "iyi": ["günler", "akşamlar", "geceler", "sabahlar"],
    "çok": ["teşekkürler", "güzel", "iyi", "yorgunum"],
    "yardım": ["lazım", "istiyorum", "edebilir"],
    "su": ["istiyorum", "lazım", "lütfen"],
    "ben": ["iyiyim", "hazırım", "geliyorum", "istiyorum"],
}


class WordPredictor:
    """Offline prefix + next-word predictor supporting EN and TR."""

    def __init__(self, language: str = "en") -> None:
        self._language = "tr" if language.startswith("tr") else "en"
        self._user_counts: Counter[str] = Counter()
        self._vocab = self._build_vocab(self._language)

    @staticmethod
    def _build_vocab(lang: str) -> list[tuple[str, int]]:
        words = _TR_WORDS if lang == "tr" else _EN_WORDS
        seen: set[str] = set()
        ranked: list[tuple[str, int]] = []
        base = len(words) + 10
        for idx, w in enumerate(words):
            wl = w.lower()
            if wl not in seen:
                seen.add(wl)
                ranked.append((wl, base - idx))
        return ranked

    def set_language(self, language: str) -> None:
        lang = "tr" if language.startswith("tr") else "en"
        if lang != self._language:
            self._language = lang
            self._vocab = self._build_vocab(lang)

    def learn_word(self, word: str) -> None:
        """Boost a user-typed word for personalized suggestions."""
        cleaned = word.strip(".,!?;:\"'()").lower()
        if len(cleaned) >= 2:
            self._user_counts[cleaned] += 50

    def learn_from_text(self, text: str) -> None:
        for tok in text.split():
            self.learn_word(tok)

    def suggest(self, current_text: str, limit: int = 5) -> list[str]:
        """
        Return up to `limit` suggested completions for `current_text`.
        - If text ends with space or is empty: suggest next words.
        - Otherwise: suggest completions matching the active word prefix.
        """
        if not current_text:
            starters = (
                ["Merhaba", "Evet", "Hayır", "Lütfen", "Yardım"]
                if self._language == "tr"
                else ["Hello", "I", "Please", "Thank", "Help"]
            )
            return starters[:limit]

        # Next-word prediction when trailing space
        if current_text[-1].isspace():
            tokens = current_text.strip().split()
            last = tokens[-1].strip(".,!?;:").lower() if tokens else ""
            next_map = _TR_NEXT if self._language == "tr" else _EN_NEXT
            if last in next_map:
                return next_map[last][:limit]
            defaults = (
                ["ve", "bir", "için", "çok", "iyi"]
                if self._language == "tr"
                else ["the", "to", "and", "is", "for"]
            )
            return defaults[:limit]

        # Active prefix match
        prefix_raw = current_text.split()[-1]
        prefix = prefix_raw.lower()
        if not prefix:
            return []

        is_all_upper = prefix_raw.isupper() and len(prefix_raw) > 1
        is_title = prefix_raw[0].isupper() and not is_all_upper

        scores: dict[str, int] = {}
        for word, rank in self._vocab:
            if word.startswith(prefix) and word != prefix:
                scores[word] = rank + self._user_counts.get(word, 0)
        for word, count in self._user_counts.items():
            if word.startswith(prefix) and word != prefix and word not in scores:
                scores[word] = count + 200

        best = sorted(scores.items(), key=lambda kv: (-kv[1], len(kv[0])))[:limit]
        results: list[str] = []
        for word, _ in best:
            if is_all_upper:
                results.append(word.upper())
            elif is_title:
                results.append(word.capitalize())
            else:
                results.append(word)
        return results

    @staticmethod
    def apply_suggestion(current_text: str, suggestion: str) -> tuple[str, str]:
        """
        Apply a chosen word suggestion to `current_text`.
        Returns (new_text, delta_to_inject) where delta_to_inject is the
        exact suffix (plus trailing space) to send via OS keystroke injection.
        """
        if not current_text or current_text[-1].isspace():
            injected = suggestion + " "
            return current_text + injected, injected

        # Replace or complete partial word at the end
        last_space = current_text.rfind(" ")
        prefix = current_text[last_space + 1 :]
        if suggestion.lower().startswith(prefix.lower()):
            rest = suggestion[len(prefix) :] + " "
            return current_text[: last_space + 1] + suggestion + " ", rest
        # Fallback if suggestion doesn't share exact prefix
        return current_text[: last_space + 1] + suggestion + " ", suggestion + " "
