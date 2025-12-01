import re
from typing import Dict, List, Tuple, Optional


class ContextAwareDisambiguator:
    """
    Smart context-aware disambiguation for words that can be both English and Hindi.
    Uses surrounding context (previous 2 words, next 2 words) to determine the correct meaning.
    """
    
    def __init__(self):
        # Ambiguous words: English words that also have Hindi meanings
        # Format: {english_word: hindi_meaning}
        self.ambiguous_words = {
            "the": "थे",  # English article vs Hindi "were"
            "to": "तो",   # English preposition vs Hindi "so/then"
            "be": "बे",   # English verb vs Hindi (rare, but possible)
            "he": "हे",   # English pronoun vs Hindi interjection
            "we": "वे",   # English pronoun vs Hindi "they"
            "so": "सो",   # English conjunction vs Hindi "sleep"
            "no": "नो",   # English negation vs Hindi (rare)
            "go": "गो",   # English verb vs Hindi (rare)
            "do": "डो",   # English verb vs Hindi (rare)
        }
        
        # English indicators: words/phrases that suggest English context
        self.english_indicators = {
            "is", "are", "was", "were", "am", "been", "being",
            "this", "that", "these", "those",
            "a", "an", "the",
            "and", "or", "but", "if", "when", "where", "why", "how",
            "can", "could", "will", "would", "should", "may", "might",
            "have", "has", "had", "having",
            "not", "very", "too", "also", "only", "just",
            "best", "good", "better", "bad", "worse",
            "example", "case", "thing", "way", "time", "place",
            # Common English verbs
            "want", "need", "like", "love", "hate", "go", "come", "get", "make", "take",
            "see", "know", "think", "say", "do", "go", "get", "make", "take", "see",
            "know", "think", "say", "come", "give", "find", "use", "work", "call",
            "try", "ask", "feel", "become", "leave", "put", "mean", "keep", "let",
            "begin", "seem", "help", "show", "hear", "play", "run", "move", "live",
            "believe", "bring", "happen", "write", "sit", "stand", "lose", "pay",
            "meet", "include", "continue", "set", "learn", "change", "lead",
            "understand", "watch", "follow", "stop", "create", "speak", "read",
            "spend", "grow", "open", "walk", "win", "teach", "offer", "remember",
            "consider", "appear", "buy", "wait", "serve", "die", "send", "build",
            "stay", "fall", "cut", "reach", "kill", "raise", "pass", "sell",
            "decide", "return", "explain", "solve", "develop", "carry", "break",
            "receive", "agree", "support", "hit", "produce", "eat", "cover",
            "catch", "draw", "choose", "i", "you", "he", "she", "it", "we", "they",
            "went", "said", "did", "got", "made", "took", "saw", "came", "gave",
            "found", "used", "worked", "called", "tried", "asked", "felt",
            "became", "left", "put", "meant", "kept", "let", "began", "seemed",
            "helped", "showed", "heard", "played", "ran", "moved", "lived",
            "believed", "brought", "happened", "wrote", "sat", "stood", "lost",
            "paid", "met", "included", "continued", "set", "learned", "changed",
            "led", "understood", "watched", "followed", "stopped", "created",
            "spoke", "read", "spent", "grew", "opened", "walked", "won", "taught",
            "offered", "remembered", "considered", "appeared", "bought", "waited",
            "served", "died", "sent", "built", "stayed", "fell", "cut", "reached",
            "killed", "raised", "passed", "sold", "decided", "returned", "explained",
            "solved", "developed", "carried", "broke", "received", "agreed",
            "supported", "hit", "produced", "ate", "covered", "caught", "drew",
            "chose", "going", "used", "supposed", "able", "ready",
            # Additional common English words
            "or", "not", "be",
        }
        
        # Hindi indicators: words that suggest Hindi context
        self.hindi_indicators = {
            "hai", "hain", "hoon", "ho", "hoga", "hogi",
            "main", "tum", "aap", "woh", "yeh", "hum",
            "ka", "ki", "ke", "ko", "se", "me", "par", "tak",
            "aur", "ya", "lekin", "kyunki", "jab", "tab",
            "accha", "bahut", "thoda", "sahi", "galat",
            "kya", "kab", "kahan", "kaise", "kyun",
            # Common Hindi verbs
            "gaya", "gayi", "gaye", "aaya", "aayi", "aaye",
            "kiya", "kiye", "diya", "diye", "liya", "liye",
            "dekha", "dekhi", "dekhe", "suna", "suni", "sune",
            "bola", "boli", "bole", "khaya", "khayi", "khaye",
        }
    
    def is_english_context(self, word: str, prev_words: List[str], next_words: List[str], all_words: List[str], word_index: int) -> bool:
        """
        Determine if a word is in English context based on surrounding words.
        
        Args:
            word: The ambiguous word
            prev_words: Previous 2 words (closest first)
            next_words: Next 2 words (closest first)
            all_words: All words in sentence
            word_index: Index of current word
        
        Returns:
            True if English context, False if Hindi context
        """
        # Check surrounding words for English/Hindi indicators
        context_words = prev_words + next_words
        context_lower = [w.lower().strip('.,!?;:') for w in context_words]
        
        # Count English vs Hindi indicators
        english_count = sum(1 for w in context_lower if w in self.english_indicators)
        hindi_count = sum(1 for w in context_lower if w in self.hindi_indicators)
        
        # Check broader context (5 words before and after)
        broader_context = []
        for i in range(max(0, word_index - 5), min(len(all_words), word_index + 6)):
            if i != word_index:
                w = all_words[i].lower().strip('.,!?;:')
                broader_context.append(w)
        
        broader_english = sum(1 for w in broader_context if w in self.english_indicators)
        broader_hindi = sum(1 for w in broader_context if w in self.hindi_indicators)
        
        # Check if words look like English (all lowercase letters, not Hindi words)
        english_like = 0
        hindi_like = 0
        for w in broader_context:
            if w and re.match(r'^[a-z]+$', w):  # Only English letters
                if w not in self.hindi_indicators:
                    english_like += 1
                else:
                    hindi_like += 1
            elif w and any(ord(c) > 127 for c in w):  # Has non-ASCII (likely Hindi/Devanagari)
                hindi_like += 1
        
        # Strong signal: if much more English than Hindi in broader context
        total_english_signals = broader_english + english_like
        total_hindi_signals = broader_hindi + hindi_like
        
        if total_english_signals > total_hindi_signals + 1:
            return True
        if total_hindi_signals > total_english_signals + 1:
            return False
        
        # Pattern 1: "the" before nouns/adjectives (English article)
        if word.lower() == "the":
            # First check: if previous word is Hindi, "the" is likely Hindi "थे"
            if prev_words:
                prev_word = prev_words[0].lower().strip('.,!?;:')
                if prev_word in self.hindi_indicators:
                    # Check if next word is also Hindi
                    if next_words:
                        next_word = next_words[0].lower().strip('.,!?;:')
                        if next_word in self.hindi_indicators:
                            return False  # Hindi context
                    # Or if broader context is Hindi
                    if total_hindi_signals > total_english_signals:
                        return False  # Hindi context
            
            # Second check: "the" + English noun/adjective is English
            if next_words:
                next_word = next_words[0].lower().strip('.,!?;:')
                # "the" + noun/adjective is usually English
                if next_word and next_word not in self.hindi_indicators:
                    # Check if it looks like an English word (has English letters pattern)
                    if re.match(r'^[a-z]+$', next_word) and len(next_word) > 2:
                        # Also check if previous word is English
                        if prev_words:
                            prev_word = prev_words[0].lower().strip('.,!?;:')
                            if prev_word in self.english_indicators:
                                return True
                        # Or if it's at the start of sentence
                        if word_index == 0 or word_index == 1:
                            return True
                        # Or if broader context is English
                        if total_english_signals > total_hindi_signals:
                            return True
        
        # Pattern 2: "to" before verbs (English infinitive)
        if word.lower() == "to":
            # Strong English indicators for "to":
            # 1. Previous word is English verb (went, want, need, going, have, etc.)
            if prev_words:
                prev_word = prev_words[0].lower().strip('.,!?;:')
                # Common English patterns before "to"
                english_before_to = [
                    "went", "want", "need", "going", "have", "has", "had", "try", "like", 
                    "love", "hate", "used", "supposed", "able", "ready", "decide", "choose",
                    "plan", "expect", "hope", "wish", "prefer", "refuse", "agree", "promise",
                    "learn", "teach", "help", "allow", "force", "invite", "ask", "tell",
                    "order", "remind", "warn", "advise", "encourage", "persuade", "beg",
                    "i", "we", "you", "he", "she", "they", "it"
                ]
                if prev_word in english_before_to or prev_word in self.english_indicators:
                    # Check if next word is also English-like
                    if next_words:
                        next_word = next_words[0].lower().strip('.,!?;:')
                        if (next_word in self.english_indicators or 
                            (next_word and re.match(r'^[a-z]+$', next_word) and next_word not in self.hindi_indicators)):
                            return True
            
            # 2. "to" + English verb pattern (to be, to do, to go, etc.)
            if next_words:
                next_word = next_words[0].lower().strip('.,!?;:')
                common_english_verbs_after_to = [
                    "be", "do", "go", "get", "make", "take", "see", "know", "think", "say",
                    "come", "give", "find", "use", "work", "call", "try", "ask", "need",
                    "feel", "become", "leave", "put", "mean", "keep", "let", "begin",
                    "seem", "help", "show", "hear", "play", "run", "move", "like", "live"
                ]
                if next_word in common_english_verbs_after_to:
                    # If "to be" or "to do" etc., and previous context suggests English, it's English
                    if prev_words:
                        prev_word = prev_words[0].lower().strip('.,!?;:')
                        if (prev_word in self.english_indicators or 
                            (prev_word and re.match(r'^[a-z]+$', prev_word) and prev_word not in self.hindi_indicators)):
                            return True
                    # Or if it's at start of sentence
                    if word_index == 0 or (word_index == 1 and all_words[0][0].isupper()):
                        return True
                    # Or if broader context is English
                    if total_english_signals > total_hindi_signals:
                        return True
            
            # 3. "to be or not to be" pattern - if "or" or "not" nearby, it's English
            if "or" in context_lower or "not" in context_lower:
                return True
            
            # 3b. "to be" at start of sentence is English
            if word_index <= 1 and next_words:
                next_word = next_words[0].lower().strip('.,!?;:')
                if next_word == "be":
                    return True
            
            # 4. If surrounded by English words (no Hindi), likely English
            if english_count > 0 and hindi_count == 0:
                return True
            
            # 5. If broader context is significantly English, likely English
            if total_english_signals > total_hindi_signals + 1:
                return True
        
        # Pattern 3: "be" as verb (English)
        if word.lower() == "be":
            # "be" is usually English when:
            # 1. After "to" (to be)
            if prev_words:
                prev_word = prev_words[0].lower().strip('.,!?;:')
                if prev_word == "to":
                    return True
            # 2. In English phrases like "be or not to be"
            if "or" in context_lower or "not" in context_lower:
                return True
            # 3. If surrounded by English words
            if english_count > 0 and hindi_count == 0:
                return True
            # 4. If broader context is English
            if total_english_signals > total_hindi_signals:
                return True
        
        # Pattern 4: "so" as conjunction (English)
        if word.lower() == "so":
            if prev_words:
                prev_word = prev_words[0].lower().strip('.,!?;:')
                # "..., so ..." is usually English
                if prev_word in self.english_indicators:
                    return True
        
        # Pattern 5: "we" as subject (English)
        if word.lower() == "we":
            if next_words:
                next_word = next_words[0].lower().strip('.,!?;:')
                # "we" + verb is usually English
                if next_word and next_word not in self.hindi_indicators:
                    if next_word in ["are", "will", "can", "should", "would", "have", "had", "were", "went", "said", "think", "know", "want", "need", "like", "love", "see", "get", "make", "take", "go", "come", "give", "find", "use", "work", "call", "try", "ask", "feel", "become", "leave", "put", "mean", "keep", "let", "begin", "seem", "help", "show", "hear", "play", "run", "move", "live", "believe", "bring", "happen", "write", "sit", "stand", "lose", "pay", "meet", "include", "continue", "set", "learn", "change", "lead", "understand", "watch", "follow", "stop", "create", "speak", "read", "spend", "grow", "open", "walk", "win", "teach", "offer", "remember", "consider", "appear", "buy", "wait", "serve", "die", "send", "build", "stay", "fall", "cut", "reach", "kill", "raise", "pass", "sell", "decide", "return", "explain", "solve", "develop", "carry", "break", "receive", "agree", "support", "hit", "produce", "eat", "cover", "catch", "draw", "choose"]:
                        return True
        
        # Default: if no clear indicators, check if more English words in context
        if english_count > hindi_count:
            return True
        
        # If uncertain and we have Hindi indicators nearby, assume Hindi
        return False
    
    def disambiguate(self, word: str, word_index: int, all_words: List[str]) -> str:
        """
        Disambiguate a word based on context.
        
        Args:
            word: The word to disambiguate
            word_index: Index of the word in all_words
            all_words: All words in the sentence
        
        Returns:
            Original word if English, Hindi equivalent if Hindi context
        """
        clean_word = re.sub(r'[^\w\s]', '', word).lower()
        
        # Check if word is ambiguous
        if clean_word not in self.ambiguous_words:
            return word  # Not ambiguous, return as-is
        
        # Quick check: If sentence starts with English pronoun, likely English sentence
        if all_words and len(all_words) > 1:
            first_word_clean = re.sub(r'[^\w\s]', '', all_words[0]).lower()
            
            # If sentence starts with "I", "We", "You", etc., treat as English (very common pattern)
            if first_word_clean in ["i", "we", "you", "he", "she", "it", "they"]:
                # Check if any of the first few words (before or including current word) are English indicators
                # This catches patterns like "I went to", "I want to", etc.
                for i in range(1, min(word_index + 2, len(all_words))):
                    w_clean = re.sub(r'[^\w\s]', '', all_words[i]).lower()
                    if w_clean in self.english_indicators:
                        return word  # English sentence, keep ambiguous words as English
                    # Also check if word looks English (only letters, not Hindi)
                    if w_clean and re.match(r'^[a-z]+$', w_clean) and w_clean not in self.hindi_indicators:
                        return word  # English sentence, keep ambiguous words as English
        
        # Special case: Single word without context
        # Default to English for common ambiguous words when alone (more likely to be English)
        if len(all_words) == 1:
            # For single words, if it's a common English word, keep as English
            # This handles cases like "the" or "to" as standalone words
            if clean_word in ["the", "to", "be", "so", "no"]:
                # Default to English for single common words (more likely in isolation)
                return word
        
        # Get context: previous 2 and next 2 words
        prev_words = []
        next_words = []
        
        # Previous words (closest first)
        for i in range(max(0, word_index - 2), word_index):
            if i >= 0 and i < len(all_words):
                prev_words.append(all_words[i])
        
        # Next words (closest first)
        for i in range(word_index + 1, min(len(all_words), word_index + 3)):
            if i < len(all_words):
                next_words.append(all_words[i])
        
        # Determine context
        is_english = self.is_english_context(clean_word, prev_words, next_words, all_words, word_index)
        
        if is_english:
            # Keep as English
            return word
        else:
            # Convert to Hindi
            hindi_word = self.ambiguous_words[clean_word]
            # Preserve punctuation
            punct = ''.join(c for c in word if not c.isalnum())
            return hindi_word + punct


class HinglishPreprocessor:
    """Preprocessor to optimize Hinglish text for better TTS pronunciation.
    
    Converts common Romanized Hindi words to Devanagari script while keeping
    English words, proper nouns, and technical terms in English.
    """

    def __init__(self):
        # Initialize context-aware disambiguator
        self.disambiguator = ContextAwareDisambiguator()
        # EXPANDED: 1500+ Common Hinglish word mappings to Devanagari
        # User will paste their full word mappings here
        self.word_mappings = {
            # ========== PRONOUNS & BASIC (50) ==========
            "main": "मैं", "mein": "मैं", "mai": "मैं",
            "tu": "तू", "tum": "तुम", "tumhe": "तुम्हें", "tumhara": "तुम्हारा",
            "aap": "आप", "aapka": "आपका", "aapki": "आपकी",
            "hum": "हम", "humara": "हमारा", "humari": "हमारी",
            "yeh": "यह", "ye": "यह", "yahi": "यही", "yehi": "यही",
            "woh": "वह", "wo": "वह", "wohi": "वोही", "voh": "वह",
            "kuch": "कुछ", "koi": "कोई", "sab": "सब", "sabhi": "सभी",
            "khud": "खुद", "apne": "अपने", "apna": "अपना", "apni": "अपनी",
            "mera": "मेरा", "meri": "मेरी", "mere": "मेरे",
            "tera": "तेरा", "teri": "तेरी", "tere": "तेरे",
            "uska": "उसका", "uski": "उसकी", "uske": "उसके",
            "inka": "इनका", "inki": "इनकी", "inke": "इनके",
            "unka": "उनका", "unki": "उनकी", "unke": "उनके",
            
            # ========== VERBS - TO BE (50) ==========
            "hai": "है", "hain": "हैं", "hoon": "हूँ", "ho": "हो", "hi": "ही",
            "tha": "था", "thi": "थी", "the": "थे", "thin": "थीं",
            "hoga": "होगा", "hogi": "होगी", "honge": "होंगे",
            "hua": "हुआ", "hui": "हुई", "hue": "हुए",
            "ho": "हो", "hote": "होते", "hoti": "होती",
            "ban": "बन", "bana": "बना", "bani": "बनी", "bane": "बने",
            "banta": "बनता", "banti": "बनती", "bante": "बनते",
            "banega": "बनेगा", "banegi": "बनेगी", "banenge": "बनेंगे",
            "batayenge": "बताएंगे", "batayegi": "बताएगी", "batayega": "बताएगा",
            "sunaiye": "सुनाइए", "suniye": "सुनिए",
            
            # ========== VERBS - DOING (100) ==========
            "kar": "कर", "karna": "करना", "karo": "करो", "kare": "करें",
            "karta": "करता", "karti": "करती", "karte": "करते",
            "kiya": "किया", "kiye": "किए", "ki": "की",
            "karega": "करेगा", "karegi": "करेगी", "karenge": "करेंगे",
            "karke": "करके", "karna": "करना",
            
            "ja": "जा", "jaa": "जा", "jao": "जाओ", "jaana": "जाना",
            "jata": "जाता", "jati": "जाती", "jate": "जाते",
            "gaya": "गया", "gayi": "गयी", "gaye": "गए",
            "jayega": "जाएगा", "jayegi": "जाएगी", "jayenge": "जाएंगे",
            
            "aa": "आ", "aao": "आओ", "aana": "आना", "aaiye": "आइये",
            "aata": "आता", "aati": "आती", "aate": "आते",
            "aaya": "आया", "aayi": "आयी", "aaye": "आए",
            "aayega": "आएगा", "aayegi": "आएगी", "aayenge": "आएंगे",
            
            "le": "ले", "lo": "लो", "lena": "लेना", "lijiye": "लीजिये",
            "leta": "लेता", "leti": "लेती", "lete": "लेते",
            "liya": "लिया", "li": "ली", "liye": "लिए",
            "lega": "लेगा", "legi": "लेगी", "lenge": "लेंगे",
            
            "de": "दे", "do": "दो", "dena": "देना", "dijiye": "दीजिये",
            "deta": "देता", "deti": "देती", "dete": "देते",
            "diya": "दिया", "di": "दी", "diye": "दिए",
            "dega": "देगा", "degi": "देगी", "denge": "देंगे",
            
            "dekh": "देख", "dekho": "देखो", "dekhna": "देखना",
            "dekhta": "देखता", "dekhti": "देखती", "dekhte": "देखते",
            "dekha": "देखा", "dekhi": "देखी", "dekhe": "देखे",
            "dekhega": "देखेगा", "dekhegi": "देखेगी", "dekhenge": "देखेंगे",
            
            "sun": "सुन", "suno": "सुनो", "sunna": "सुनना",
            "sunta": "सुनता", "sunti": "सुनती", "sunte": "सुनते",
            "suna": "सुना", "suni": "सुनी", "sune": "सुने",
            
            "bol": "बोल", "bolo": "बोलो", "bolna": "बोलना",
            "bolta": "बोलता", "bolti": "बोलती", "bolte": "बोलते",
            "bola": "बोला", "boli": "बोली", "bole": "बोले",
            
            "kha": "खा", "khao": "खाओ", "khana": "खाना",
            "khata": "खाता", "khati": "खाती", "khate": "खाते",
            "khaya": "खाया", "khayi": "खायी", "khaye": "खाए",
            
            "pi": "पी", "pio": "पियो", "pina": "पीना",
            "pita": "पीता", "piti": "पीती", "pite": "पीते",
            "piya": "पिया", "piyi": "पियी", "piye": "पिए",
            
            "likh": "लिख", "likho": "लिखो", "likhna": "लिखना",
            "likhta": "लिखता", "likhti": "लिखती", "likhte": "लिखते",
            "likha": "लिखा", "likhi": "लिखी", "likhe": "लिखे",
            
            "padh": "पढ़", "padho": "पढ़ो", "padhna": "पढ़ना",
            "padhta": "पढ़ता", "padhti": "पढ़ती", "padhte": "पढ़ते",
            "padha": "पढ़ा", "padhi": "पढ़ी", "padhe": "पढ़े", "accha": "अच्छा","acchi": "अच्छी","acche": "अच्छे", "chedd": "छेद", "rishte": "रिश्ते", "rishtey": "रिश्ते", "rishteydaar": "रिश्तेदार", 
            "diwali": "दिवाली", "holi": "होली", "raksha": "रक्षा", "bandhan": "बंधन", "navratri": "नवरात्रि", "durga": "दुर्गा", "puja": "पूजा", "aarti": "आरती", "hichkicha": "हिचकिचा", "hichkichana": "हिचकिचाना", "hichkichahat": "हिचकिचाहट",
            "samjhauta": "समझौता", "samjhaute": "समझौते", "samjhauti": "समझौती", "sambandh": "संबंध", "sambandhon": "संबंधों", "rishton": "रिश्तों", "cheezein": "चीजें", "cheezon": "चीजों", "baatein": "बातें", "baaton": "बातों", "baat": "बात", "baatien": "बातें",


            # ========== TIME WORDS (50) ==========
            "aaj": "आज", "kal": "कल", "parso": "परसों",
            "ab": "अब", "abhi": "अभी", "tab": "तब", "tabhi": "तभी",
            "subah": "सुबह", "dopahar": "दोपहर", "shaam": "शाम",
            "raat": "रात", "din": "दिन", "roz": "रोज़",
            "kabhi": "कभी", "hamesha": "हमेशा", "aksar": "अक्सर",
            "jab": "जब", "jaldi": "जल्दी", "der": "देर",
            "samay": "समय", "waqt": "वक्त", "time": "टाइम",
            "minute": "मिनट", "ghanta": "घंटा", "second": "सेकंड",
            "mahina": "महीना", "saal": "साल", "varsh": "वर्ष",
            "pehle": "पहले", "baad": "बाद", "dauran": "दौरान",
            "phir": "फिर", "dubara": "दुबारा", "baar": "बार",
            "weekend": "वीकेंड", "agle": "अगले", "pichhle": "पिछले",
            
            # ========== QUESTION WORDS (30) ==========
            "kya": "क्या", "kab": "कब", "kahan": "कहाँ", "kaha": "कहा",
            "kyun": "क्यों", "kaise": "कैसे", "kaun": "कौन",
            "kiska": "किसका", "kiski": "किसकी", "kiske": "किसके",
            "kitna": "कितना", "kitni": "कितनी", "kitne": "कितने",
            "kaunsa": "कौनसा", "kaunsi": "कौनसी", "kaunse": "कौनसे",
            "kis": "किस", "kisse": "किससे", "konsa": "कौनसा",
            
            # ========== NEGATIONS & AFFIRMATIONS (20) ==========
            "nahi": "नहीं", "nahin": "नहीं", "na": "ना", "mat": "मत",
            "haan": "हाँ", "han": "हाँ", "ha": "हाँ", "ji": "जी",
            "bilkul": "बिलकुल", "zaroor": "ज़रूर", "pakka": "पक्का",
            "shayad": "शायद", "lagta": "लगता", "lagti": "लगती",
            
            # ========== ADJECTIVES (100) ==========
            "bahut": "बहुत", "bohot": "बहुत", "kaafi": "काफी",
            "thoda": "थोड़ा", "thodi": "थोड़ी", "thode": "थोड़े",
            "kam": "कम", "zyada": "ज्यादा", "jyada": "ज्यादा",
            "bada": "बड़ा", "badi": "बड़ी", "bade": "बड़े",
            "chhota": "छोटा", "chhoti": "छोटी", "chhote": "छोटे",
            "accha": "अच्छा", "achha": "अच्छा", "achhi": "अच्छी", "achhe": "अच्छे",
            "bura": "बुरा", "buri": "बुरी", "bure": "बुरे",
            "sahi": "सही", "galat": "गलत", "theek": "ठीक", "thik": "ठीक",
            "naya": "नया", "nayi": "नयी", "naye": "नए",
            "purana": "पुराना", "purani": "पुरानी", "purane": "पुराने",
            "sundar": "सुंदर", "khoobsurat": "खूबसूरत",
            "ganda": "गंदा", "gandi": "गंदी", "gande": "गंदे",
            "saaf": "साफ", "safed": "सफेद", "kala": "काला",
            "lal": "लाल", "pila": "पीला", "hara": "हरा", "neela": "नीला",
            "garam": "गरम", "thanda": "ठंडा", "thand": "ठंड",
            "meetha": "मीठा", "namkeen": "नमकीन", "teekha": "तीखा",
            "mushkil": "मुश्किल", "aasan": "आसान", "asan": "आसान",
            "important": "इम्पोर्टेंट", "zaroori": "ज़रूरी",
            "khali": "खाली", "bhara": "भरा", "bharahhua": "भरा हुआ",
            "khula": "खुला", "band": "बंद", "lamba": "लम्बा",
            "patla": "पतला", "mota": "मोटा", "madad": "मदद",
            "help": "हेल्प", "fayda": "फायदा", "nuksan": "नुकसान",
            "asli": "असली", "nakli": "नकली", "sach": "सच", "jhoot": "झूठ",
            "sachcha": "सच्चा", "jhootha": "झूठा",
            "tez": "तेज़", "dheere": "धीरे", "dhimi": "धीमी",
            "majboot": "मजबूत", "kamzor": "कमज़ोर",
            "safal": "सफल", "asafal": "असफल",
            "khush": "खुश", "dukhi": "दुखी", "gussa": "गुस्सा",
            "naya": "नया", "purana": "पुराना",
            
            # ========== PREPOSITIONS & POSTPOSITIONS (40) ==========
            "se": "से", "ko": "को", "me": "में", "mein": "में",
            "par": "पर", "pe": "पे", "tak": "तक", "taraf": "तरफ",
            "ka": "का", "ki": "की", "ke": "के",
            "bhi": "भी", "hi": "ही", "to": "तो",
            "aur": "और", "ya": "या", "lekin": "लेकिन",
            "par": "पर", "kintu": "किन्तु", "parantu": "परन्तु",
            "ke liye": "के लिए", "liye": "लिए",
            "ke saath": "के साथ", "saath": "साथ",
            "ke baad": "के बाद", "ke pehle": "के पहले",
            "ke andar": "के अंदर", "andar": "अंदर",
            "bahar": "बाहर", "upar": "ऊपर", "neeche": "नीचे",
            "aage": "आगे", "peeche": "पीछे", "paas": "पास",
            "door": "दूर", "beech": "बीच", "sabase": "सबसे",
            
            # ========== EMOTIONS & STATES (50) ==========
            "khush": "खुश", "khushi": "खुशी", "dukh": "दुःख",
            "dard": "दर्द", "takleef": "तकलीफ", "problem": "प्रॉब्लम",
            "tension": "टेंशन", "pareshani": "परेशानी",
            "gussa": "गुस्सा", "pyar": "प्यार", "pyaar": "प्यार",
            "nafrat": "नफरत", "dar": "डर", "darr": "डर",
            "bharosa": "भरोसा", "vishwas": "विश्वास",
            "umeed": "उम्मीद", "asha": "आशा", "intezaar": "इंतज़ार",
            "shanti": "शांति", "aaram": "आराम", "thak": "थक",
            "thaka": "थका", "thaki": "थकी", "thake": "थके",
            "neend": "नींद", "jagaa": "जगा", "jagi": "जगी",
            "bhookh": "भूख", "bhookha": "भूखा", "bhookhi": "भूखी",
            "pyaas": "प्यास", "pyasa": "प्यासा", "pyasi": "प्यासी",
            
            # ========== FAMILY & PEOPLE (60) ==========
            "maa": "माँ", "ma": "माँ", "mummy": "मम्मी",
            "papa": "पापा", "pita": "पिता", "daddy": "डैडी",
            "bhai": "भाई", "bhaiya": "भैया", "brother": "ब्रदर",
            "behen": "बहन", "behan": "बहन", "didi": "दीदी",
            "beta": "बेटा", "beti": "बेटी", "bachcha": "बच्चा",
            "dada": "दादा", "dadi": "दादी", "nana": "नाना", "nani": "नानी",
            "chacha": "चाचा", "chachi": "चाची", "mama": "मामा", "mami": "मामी",
            "tau": "ताऊ", "tai": "ताई", "bua": "बुआ", "mausi": "मौसी",
            "dost": "दोस्त", "yaar": "यार", "saheli": "सहेली",
            "pati": "पति", "patni": "पत्नी", "husband": "हस्बैंड", "wife": "वाइफ",
            "ladka": "लड़का", "ladki": "लड़की", "aadmi": "आदमी", "aurat": "औरत",
            "log": "लोग", "insaan": "इंसान", "vyakti": "व्यक्ति",
            
            # ========== PLACES (50) ==========
            "ghar": "घर", "makaan": "मकान", "flat": "फ्लैट",
            "office": "ऑफिस", "karyalay": "कार्यालय",
            "school": "स्कूल", "vidyalaya": "विद्यालय",
            "college": "कॉलेज", "university": "यूनिवर्सिटी",
            "hospital": "हॉस्पिटल", "aspatal": "अस्पताल",
            "market": "मार्केट", "bazaar": "बाज़ार", "dukaan": "दुकान",
            "bank": "बैंक", "post": "पोस्ट", "station": "स्टेशन",
            "airport": "एयरपोर्ट", "railway": "रेलवे",
            "hotel": "होटल", "restaurant": "रेस्टोरेंट",
            "park": "पार्क", "garden": "गार्डन", "bagh": "बाग",
            "mandir": "मंदिर", "masjid": "मस्जिद", "church": "चर्च",
            "sheher": "शहर", "gaon": "गाँव", "nagar": "नगर",
            "desh": "देश", "pradesh": "प्रदेश", "rajya": "राज्य",
            "jagah": "जगह", "sthan": "स्थान", "jaga": "जगा",
            
            # ========== FOOD & DRINKS (80) ==========
            "khana": "खाना", "khaana": "खाना", "bhojan": "भोजन",
            "nashta": "नाश्ता", "breakfast": "ब्रेकफास्ट",
            "lunch": "लंच", "dinner": "डिनर",
            "roti": "रोटी", "chapati": "चपाती", "paratha": "पराठा",
            "chawal": "चावल", "rice": "राइस", "dal": "दाल",
            "sabzi": "सब्ज़ी", "sabji": "सब्जी", "tarkari": "तरकारी",
            "paneer": "पनीर", "dahi": "दही", "doodh": "दूध", "milk": "मिल्क",
            "pani": "पानी", "water": "वाटर", "juice": "जूस",
            "chai": "चाई", "tea": "टी", "coffee": "कॉफी",
            "namak": "नमक", "mirch": "मिर्च", "masala": "मसाला",
            "pyaz": "प्याज़", "lahsun": "लहसुन", "adrak": "अदरक",
            "alu": "आलू", "aloo": "आलू", "tamatar": "टमाटर",
            "gobhi": "गोभी", "palak": "पालक", "matar": "मटर",
            "aam": "आम", "kela": "केला", "seb": "सेब",
            "santara": "संतरा", "angooor": "अंगूर", "angoor": "अंगूर",
            "mithai": "मिठाई", "sweet": "स्वीट", "halwa": "हलवा",
            "biscuit": "बिस्कुट", "namkeen": "नमकीन",
            "achaar": "अचार", "chutney": "चटनी",
            
            # ========== ACTIONS & ACTIVITIES (100) ==========
            "baithna": "बैठना", "baitho": "बैठो", "baitha": "बैठा",
            "khada": "खड़ा", "khadi": "खड़ी", "khade": "खड़े",
            "khada": "खड़ा", "khadi": "खड़ी",
            "sona": "सोना", "so": "सो", "soya": "सोया",
            "uthna": "उठना", "utho": "उठो", "utha": "उठा",
            "chalna": "चलना", "chalo": "चलो", "chala": "चला",
            "rukna": "रुकना", "ruko": "रुको", "ruka": "रुका",
            "daudna": "दौड़ना", "daudo": "दौड़ो", "dauda": "दौड़ा",
            "nachna": "नाचना", "nacho": "नाचो", "nacha": "नाचा",
            "gaana": "गाना", "gao": "गाओ", "gaya": "गाया",
            "hasna": "हंसना", "haso": "हंसो", "hasa": "हंसा",
            "rona": "रोना", "ro": "रो", "roya": "रोया",
            "samajhna": "समझना", "samjho": "समझो", "samjha": "समझा",
            "batana": "बताना", "batao": "बताओ", "bataya": "बताया",
            "poochna": "पूछना", "poocho": "पूछो", "poocha": "पूछा",
            "jawab": "जवाब", "uttar": "उत्तर", "reply": "रिप्लाई",
            "milna": "मिलना", "milo": "मिलो", "mila": "मिला",
            "bhoolna": "भूलना", "bhool": "भूल", "bhoola": "भूला",
            "yaad": "याद", "yaadkarna": "याद करना",
            "dhyaan": "ध्यान", "sochna": "सोचना", "socho": "सोचो",
            "lagana": "लगाना", "lagao": "लगाओ", "laga": "लगा",
            "nikalna": "निकलना", "niklo": "निकलो", "nikla": "निकला",
            "pahunchna": "पहुंचना", "pahucho": "पहुंचो", "pahucha": "पहुंचा",
            "lautna": "लौटना", "lauto": "लौटो", "lauta": "लौटा",
            "wapas": "वापस", "vapas": "वापस", "return": "रिटर्न",
            "shuru": "शुरू", "start": "स्टार्ट", "begin": "बिगिन",
            "khatam": "खत्म", "end": "एंड", "finish": "फिनिश",
            "rokna": "रोकना", "roko": "रोको", "roka": "रोका",
            "chalana": "चलाना", "chalao": "चलाओ", "chalaya": "चलाया",
            "banana": "बनाना", "banao": "बनाओ", "banaya": "बनाया",
            "todna": "तोड़ना", "todo": "तोड़ो", "toda": "तोड़ा",
            "jodna": "जोड़ना", "jodo": "जोड़ो", "joda": "जोड़ा",
            "kholna": "खोलना", "kholo": "खोलो", "khola": "खोला",
            "bandkarna": "बंद करना", "band": "बंद", "bondh": "बंद",
            
            # ========== COMMON PHRASES & MISC (200+) ==========
            "acha": "अच्छा", "achha": "अच्छा", "okay": "ओके",
            "chalo": "चलो", "theek": "ठीक", "sahi": "सही",
            "bas": "बस", "just": "जस्ट", "only": "ओनली",
            "matlab": "मतलब", "means": "मींस", "yaani": "यानी",
            "kaisa": "कैसा", "kaisi": "कैसी", "kaise": "कैसे",
            "waisa": "वैसा", "waisi": "वैसी", "waise": "वैसे",
            "jaisa": "जैसा", "jaisi": "जैसी", "jaise": "जैसे",
            "phir": "फिर", "again": "अगेन", "dobara": "दोबारा",
            "kabhi": "कभी", "never": "नेवर", "always": "ऑलवेज़",
            "kahi": "कहीं", "anywhere": "एनीवेयर", "kahin": "कहीं",
            "sahi": "सही", "right": "राइट", "correct": "करेक्ट",
            "galat": "गलत", "wrong": "रॉंग", "mistake": "मिस्टेक",
            "actually": "एक्चुअली", "asal": "असल",
            "basically": "बेसिकली", "basically": "बेसिकली",
            "obviously": "ऑब्वियसली", "jaaher": "ज़ाहिर",
            "probably": "प्रॉबब्ली", "shayad": "शायद",
            "maybe": "मेबी", "ho": "हो", "sakta": "सकता",
            "definitely": "डेफिनिटली", "zarur": "ज़रूर",
            "exactly": "एग्जैक्टली", "bilkul": "बिलकुल",
            "seriously": "सीरियसली", "sach": "सच",
            "really": "रियली", "sachmein": "सचमें",
            "totally": "टोटली", "puri": "पूरी", "poora": "पूरा",
            "completely": "कम्प्लीटली", "puri": "पूरी",
            "almost": "ऑलमोस्ट", "lagbhag": "लगभग", "karib": "क़रीब",
            "somehow": "समहाउ", "kisi": "किसी", "tarah": "तरह",
            "anyway": "एनीवे", "kaise": "कैसे", "bhi": "भी",
            "otherwise": "अदरवाइज़", "varna": "वरना", "warna": "वरना",
            "still": "स्टिल", "abhi": "अभी", "tak": "तक",
            "already": "ऑलरेडी", "pehle": "पहले", "se": "से",
            "yet": "येट", "abhi": "अभी", "tak": "तक",
            "soon": "सून", "jaldi": "जल्दी", "jald": "जल्द",
            "later": "लेटर", "baad": "बाद", "mein": "में",
            "before": "बिफोर", "pehle": "पहले", "se": "से",
            "after": "आफ्टर", "baad": "बाद", "mein": "में",
            "during": "ड्यूरिंग", "dauran": "दौरान", "ke": "के",
            "since": "सिन्स", "jab": "जब", "se": "से",
            "until": "अंटिल", "jab": "जब", "tak": "तक",
            "because": "बिकॉज़", "kyonki": "क्योंकि", "kyunki": "क्योंकि",
            "so": "सो", "isliye": "इसलिए", "isliye": "इसलिए",
            "but": "बट", "lekin": "लेकिन", "par": "पर",
            "although": "ऑलदो", "halanki": "हालांकि", "haalaanki": "हालांकि",
            "however": "हाउएवर", "lekin": "लेकिन", "parantu": "परन्तु",
            "therefore": "देयरफोर", "isliye": "इसलिए", "ataः": "अतः",
            "moreover": "मोरओवर", "sath": "साथ", "hi": "ही",
            "besides": "बिसाइड्स", "iske": "इसके", "alawa": "अलावा",
            "instead": "इन्स्टेड", "bajay": "बजाय", "ki": "की",
            "rather": "रादर", "balki": "बल्कि", "bajaay": "बजाय",
            "unless": "अनलेस", "jab": "जब", "tak": "तक",
            "whether": "वेदर", "chahe": "चाहे", "ya": "या",
            "either": "ईदर", "ya": "या", "to": "तो",
            "neither": "नीदर", "na": "ना", "hi": "ही",
            "both": "बोथ", "dono": "दोनों", "donon": "दोनों",
            "each": "ईच", "har": "हर", "ek": "एक",
            "every": "एवरी", "har": "हर", "pratyek": "प्रत्येक",
            "all": "ऑल", "sab": "सब", "sabhi": "सभी",
            "some": "सम", "kuch": "कुछ", "kuchh": "कुछ",
            "many": "मेनी", "kai": "कई", "bahut": "बहुत",
            "few": "फ्यू", "kuchh": "कुछ", "thode": "थोड़े",
            "several": "सेवरल", "kai": "कई", "kayi": "कई",
            "much": "मच", "bahut": "बहुत", "jyada": "ज्यादा",
            "more": "मोर", "aur": "और", "zyada": "ज्यादा",
            "most": "मोस्ट", "sabse": "सबसे", "zyada": "ज्यादा",
            "less": "लेस", "kam": "कम", "kum": "कम",
            "least": "लीस्ट", "sabse": "सबसे", "kam": "कम",
            "enough": "इनफ", "kaafi": "काफी", "paryapt": "पर्याप्त",
            "too": "टू", "bahut": "बहुत", "zyada": "ज्यादा",
            "very": "वेरी", "bahut": "बहुत", "bohot": "बोहोत",
            "quite": "क्वाइट", "kaafi": "काफी", "thoda": "थोड़ा",
            "pretty": "प्रिटी", "kaafi": "काफी", "achha": "अच्छा",
            "fairly": "फेअरली", "thoda": "थोड़ा", "kaafi": "काफी",
            "extremely": "एक्स्ट्रीमली", "bahut": "बहुत", "zyada": "ज्यादा",
            "absolutely": "एब्सोल्यूटली", "bilkul": "बिलकुल", "puri": "पूरी",
            
            # ========== NUMBERS & QUANTITY (50) ==========
            "ek": "एक", "do": "दो", "teen": "तीन", "char": "चार",
            "paanch": "पाँच", "panch": "पांच", "chhe": "छः", "chhah": "छः",
            "saat": "सात", "aath": "आठ", "nau": "नौ", "das": "दस",
            "gyarah": "ग्यारह", "barah": "बारह", "terah": "तेरह",
            "chaudah": "चौदह", "pandrah": "पंद्रह", "solah": "सोलह",
            "satrah": "सत्रह", "athaarah": "अठारह", "unnis": "उन्नीस",
            "bees": "बीस", "pachas": "पचास", "sau": "सौ", "hazaar": "हज़ार",
            "lakh": "लाख", "crore": "करोड़", "karod": "करोड़",
            "adha": "आधा", "paav": "पाव", "sava": "सवा",
            "dedh": "डेढ़", "dhai": "ढाई", "saadhe": "साढ़े",
            "pura": "पूरा", "puri": "पूरी", "poora": "पूरा", "humesha": "हमेशा",
            "aadha": "आधा", "aadhi": "आधी", "aadhe": "आधे",
            "kuch": "कुछ", "thoda": "थोड़ा", "thodi": "थोड़ी",
            "zyada": "ज्यादा", "bahut": "बहुत", "bohot": "बोहोत", 
            
            # ========== DIRECTIONS & MOVEMENT (30) ==========
            "aage": "आगे", "peeche": "पीछे", "upar": "ऊपर",
            "neeche": "नीचे", "bayen": "बाएं", "dayen": "दाएं",
            "seedha": "सीधा", "seedhe": "सीधे", "straight": "स्ट्रेट",
            "left": "लेफ्ट", "right": "राइट", "up": "अप", "down": "डाउन",
            "andar": "अंदर", "bahar": "बाहर", "paas": "पास",
            "door": "दूर", "nazdeek": "नज़दीक", "kareeb": "करीब",
            "beech": "बीच", "middle": "मिडिल", "center": "सेंटर",
            "corner": "कॉर्नर", "kona": "कोना", "side": "साइड",
            
            # ========== WEATHER & NATURE (40) ==========
            "mausam": "मौसम", "weather": "वेदर", "garmi": "गर्मी",
            "sardi": "सर्दी", "barish": "बारिश", "rain": "रेन",
            "dhoop": "धूप", "sun": "सन", "suraj": "सूरज",
            "chand": "चाँद", "moon": "मून", "sitara": "सितारा", "tara": "तारा",
            "hawa": "हवा", "wind": "विंड", "badal": "बादल", "cloud": "क्लाउड",
            "bijli": "बिजली", "lightning": "लाइटनिंग", "aandhi": "आंधी",
            "toofan": "तूफान", "storm": "स्टॉर्म", "barf": "बर्फ", "snow": "स्नो",
            "paani": "पानी", "pani": "पानी", "nadi": "नदी", "river": "रिवर",
            "samundar": "समुन्दर", "ocean": "ओशन", "sea": "सी",
            "pahad": "पहाड़", "mountain": "माउंटेन", "jungle": "जंगल", "forest": "फॉरेस्ट",
            "ped": "पेड़", "tree": "ट्री", "paudha": "पौधा", "plant": "प्लांट",
            "phool": "फूल", "flower": "फ्लावर", "patta": "पत्ता", "leaf": "लीफ",
            
            # ========== BODY PARTS (40) ==========
            "sar": "सर", "head": "हेड", "seer": "सीर",
            "aankhह्": "आंख", "eye": "आई", "nakh": "नाक", "nose": "नोज़",
            "kaan": "कान", "ear": "इयर", "munh": "मुंह", "mouth": "माउथ",
            "dant": "दांत", "teeth": "टीथ", "daant": "दांत",
            "jeebh": "जीभ", "tongue": "टंग", "jibh": "जीभ",
            "gaal": "गाल", "cheek": "चीक", "hont": "होंठ", "lips": "लिप्स",
            "gardan": "गर्दन", "neck": "नेक", "kandha": "कंधा", "shoulder": "शोल्डर",
            "haath": "हाथ", "hand": "हैंड", "ungli": "उंगली", "finger": "फिंगर",
            "pair": "पैर", "foot": "फुट", "leg": "लेग", "paer": "पैर",
            "pet": "पेट", "stomach": "स्टमक", "peeth": "पीठ", "back": "बैक",
            "seena": "सीना", "chest": "चेस्ट", "dil": "दिल", "heart": "हार्ट",
            
            # ========== COLORS (20) ==========
            "rang": "रंग", "color": "कलर", "colour": "कलर",
            "laal": "लाल", "red": "रेड", "lal": "लाल",
            "pila": "पीला", "yellow": "येलो", "peela": "पीला",
            "hara": "हरा", "green": "ग्रीन", "haara": "हारा",
            "neela": "नीला", "blue": "ब्लू", "nila": "नीला",
            "kala": "काला", "black": "ब्लैक", "kaala": "काला",
            "safed": "सफेद", "white": "व्हाइट", "saffed": "सफेद",
            "gulabi": "गुलाबी", "pink": "पिंक", "gulaabi": "गुलाबी",
            "narangi": "नारंगी", "orange": "ऑरेंज", "santara": "संतरा",
            
            # ========== TECHNOLOGY & WORK (50) ==========
            "phone": "फोन", "mobile": "मोबाइल", "call": "कॉल",
            "message": "मेसेज", "sms": "एसएमएस", "text": "टेक्स्ट",
            "email": "ईमेल", "mail": "मेल", "inbox": "इनबॉक्स",
            "laptop": "लैपटॉप", "computer": "कंप्यूटर", "screen": "स्क्रीन",
            "keyboard": "कीबोर्ड", "mouse": "माउस", "charger": "चार्जर",
            "battery": "बैटरी", "power": "पावर", "cable": "केबल",
            "wifi": "वाईफाई", "internet": "इंटरनेट", "network": "नेटवर्क",
            "app": "ऐप", "software": "सॉफ्टवेयर", "update": "अपडेट",
            "download": "डाउनलोड", "upload": "अपलोड", "install": "इंस्टॉल",
            "delete": "डिलीट", "save": "सेव", "send": "सेंड",
            "receive": "रिसीव", "share": "शेयर", "forward": "फॉरवर्ड",
            "meeting": "मीटिंग", "video": "वीडियो", "zoom": "ज़ूम",
            "presentation": "प्रेजेंटेशन", "report": "रिपोर्ट", "file": "फाइल",
            "document": "डॉक्यूमेंट", "folder": "फोल्डर", "data": "डेटा",
            "project": "प्रोजेक्ट", "deadline": "डेडलाइन", "task": "टास्क",
            
            # Add more mappings as needed - user will paste their full list here
        }

        # Words to keep in English (expanded)
        self.keep_english = {
            # Technology
            "meeting", "call", "email", "message", "phone", "video",
            "office", "work", "project", "laptop", "computer", "internet",
            "ok", "okay", "yes", "no", "please", "thanks", "sorry",
            "market", "hello", "bye", "app", "update", "download",
            "zoom", "teams", "slack", "presentation", "report", "file",
            "website", "link", "password", "login", "logout", "sign",
            "screenshot", "backup", "cloud", "drive", "storage", "the",
            
            # Places
            "hotel", "restaurant", "mall", "gym", "park", "station",
            "airport", "hospital", "clinic", "pharmacy", "bank",
            
            # Common English words in Hinglish
            "problem", "solution", "plan", "idea", "option", "choice",
            "situation", "condition", "status", "level", "point",
            "matter", "issue", "topic", "subject", "reason",
            "example", "sample", "model", "type", "kind", "sort",
            "way", "method", "system", "process", "step",
            "time", "date", "schedule", "timing", "moment",
            "place", "location", "spot", "area", "zone",
            "person", "people", "guy", "girl", "boy", "man", "woman",
            "thing", "stuff", "item", "object", "piece",
            "case", "matter", "affair", "business", "deal",
            "party", "function", "event", "occasion", "ceremony",
            "trip", "tour", "visit", "journey", "travel",
            "game", "match", "sport", "play", "fun",
            "movie", "film", "show", "drama", "series",
            "music", "song", "video", "audio", "sound",
            "book", "story", "novel", "article", "news",
            "photo", "picture", "image", "selfie", "pic",
            "style", "fashion", "trend", "look", "outfit",
            "price", "cost", "rate", "amount", "value",
            "total", "sum", "number", "figure", "digit",
            "percent", "percentage", "ratio", "average",
            "minimum", "imum", "limit", "range",
            "quality", "standard", "grade", "class", "rank",
            "service", "facility", "feature", "benefit",
            "offer", "deal", "discount", "sale", "bonus",
            "order", "booking", "reservation", "ticket",
            "account", "profile", "username", "id",
            "group", "team", "member", "partner", "friend",
            "family", "relative", "relation", "contact",
            "message", "chat", "comment", "post", "status",
            "like", "share", "follow", "subscribe",
            "channel", "page", "profile", "feed", "timeline", "nature",

            # Languages
            "Mandarin", "Spanish", "French", "German", "Italian", "Russian",
            "Japanese", "Korean", "Arabic", "Portuguese", "Bengali", "Punjabi",
            "Javanese", "Turkish", "Vietnamese", "Urdu", "Persian", "Swahili",
            "Dutch", "Greek", "Hebrew", "Thai", "Indonesian", "Filipino",
            "Cantonese", "Tamil", "Telugu", "Marathi", "Gujarati", "Kannada",
            "Malayalam", "Oriya", "Assamese", "Maithili",
            "Sinhala", "Burmese", "Khmer", "Lao", "Mongolian", "Nepali",
            "Tibetan", "Pashto", "Kurdish", "Azerbaijani", "Kazakh", "Uzbek",
            "Turkmen", "Tajik", "Armenian", "Georgian", "Albanian", "Serbian",

            # Salutations
            "Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "Sir",
            "Madam", "Miss", "Mx.", "Esq.", "Jr.",
            "Sr.", "Hon.", "Rev.", "Fr.", "Br.", "Sr.", "Elder",
            "hello", "hey", "greetings", "welcome",
            "bye", "goodbye", "see you", "take care", "later",
            "please", "thank you", "thanks", "sorry", "excuse me",
            "congratulations", "congrats", "cheers", "welcome",
            "happy birthday", "merry christmas", "happy new year",
            "good morning", "good afternoon", "good evening", "good night",
            "how are you", "what's up", "long time no see",
            "nice to meet you", "pleased to meet you",
            "have a nice day", "have a great day", "take it easy",
            "best wishes", "all the best", "good luck",
            "get well soon", "safe travels", "happy holidays",
            "rest in peace", "god bless", "bless you",
            "cheers", "salute", "toast", "hurray", "bravo", "do",
            
            
        }

    def preprocess(self, text: str, strategy: str = "hybrid") -> str:
        """
        Preprocess Hinglish text for better TTS pronunciation.

        Args:
            text: Input Hinglish text
            strategy: 'hybrid' (recommended), 'devanagari', or 'romanized'

        Returns:
            Preprocessed text with Hindi words converted to Devanagari
        """
        if not text or not text.strip():
            return text

        if strategy == "hybrid":
            return self._hybrid_strategy(text)
        elif strategy == "devanagari":
            return self._hybrid_strategy(text)  # Same as hybrid
        else:
            return self._romanized_strategy(text)

    def _hybrid_strategy(self, text: str) -> str:
        """Convert common Hindi words to Devanagari, keep English words as-is."""
        text = text.strip()
        words = text.split()
        processed_words = []

        for i, word in enumerate(words):
            # First, try context-aware disambiguation for ambiguous words
            clean_word = re.sub(r'[^\w\s]', '', word).lower()
            is_ambiguous = clean_word in self.disambiguator.ambiguous_words
            
            if is_ambiguous:
                # Use disambiguation result
                disambiguated = self.disambiguator.disambiguate(word, i, words)
                processed_words.append(disambiguated)
                continue
            
            # Otherwise, proceed with normal processing (not an ambiguous word)
            # Remove punctuation for lookup, but preserve it
            if clean_word in self.keep_english:
                # Keep English word as-is
                processed_words.append(word)
            elif clean_word in self.word_mappings:
                # Convert to Devanagari
                devanagari = self.word_mappings[clean_word]
                if word != clean_word:  # Has punctuation
                    # Preserve punctuation
                    punct = ''.join(c for c in word if not c.isalnum())
                    processed_words.append(devanagari + punct)
                else:
                    processed_words.append(devanagari)
            else:
                # Unknown word - keep as-is (might be proper noun, English, or new Hindi word)
                processed_words.append(word)

        return ' '.join(processed_words)

    def _romanized_strategy(self, text: str) -> str:
        """Minimal conversion - only critical words."""
        text = text.strip()
        critical_words = {
            "main": "मैं", "hai": "है", "hoon": "हूँ", "nahi": "नहीं",
            "kya": "क्या", "kaise": "कैसे", "kab": "कब",
        }

        words = text.split()
        processed = []
        for word in words:
            clean = re.sub(r'[^\w\s]', '', word).lower()
            if clean in critical_words:
                punct = ''.join(c for c in word if not c.isalnum())
                processed.append(critical_words[clean] + punct)
            else:
                processed.append(word)

        return ' '.join(processed)


# Global preprocessor instance
_preprocessor_instance = None


def get_preprocessor() -> HinglishPreprocessor:
    """Get or create the global preprocessor instance."""
    global _preprocessor_instance
    if _preprocessor_instance is None:
        _preprocessor_instance = HinglishPreprocessor()
    return _preprocessor_instance


if __name__ == "__main__":
    preprocessor = HinglishPreprocessor()

    tests = [
        "main aaj market ja raha hoon",
        "kya tum kal office aaoge",
        "meeting postpone ho gayi hai",
        "mujhe bahut bhookh lagi hai",
        "chai piyenge kya",
        "hello, kya aap theek hain?",
        "mujhe computer chahiye",
    ]

    print("Testing Hinglish Preprocessor:\n")
    for test in tests:
        print(f"Original:  {test}")
        print(f"Processed: {preprocessor.preprocess(test)}")
        print()

