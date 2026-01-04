"""
Mixed-Language Query Normalizer
Handles queries mixing English and transliterated regional terms (code-mixing).

Task 37.4: Create Mixed-Language Query Normalizer
- Detect and handle queries mixing English and transliterated regional terms
- Identify language boundaries in mixed queries
- Translate regional terms while preserving technical English terms
- Maintain query intent during normalization
"""

import logging
import re
from typing import List, Tuple, Dict, Optional

logger = logging.getLogger(__name__)


class MixedLanguageNormalizer:
    """
    Normalizes mixed-language queries (code-mixed queries).
    
    This class handles queries that mix English technical terms with
    transliterated regional language terms (primarily Hindi/Urdu).
    
    Examples:
    - "citrus me HLB bimari ka ilaj" → "citrus HLB disease treatment"
    - "canker ke liye government scheme" → "canker government scheme"
    - "psyllid control kaise kare" → "psyllid control methods"
    
    Task 37.4: Mixed-Language Query Normalization
    - Identifies language boundaries in mixed queries
    - Translates regional terms to English
    - Preserves technical agricultural terms (citrus, HLB, canker, etc.)
    - Maintains query intent and meaning
    """
    
    # Hindi/Urdu to English translation dictionary for common agricultural terms
    REGIONAL_TRANSLATIONS = {
        # Disease-related terms
        "bimari": "disease",
        "beemari": "disease",
        "rog": "disease",
        "ilaj": "treatment",
        "ilaaj": "treatment",
        "upchar": "treatment",
        "dawa": "medicine",
        "davai": "medicine",
        "aushadhi": "medicine",
        
        # Question words and verbs
        "kya": "what",
        "kaise": "how",
        "kab": "when",
        "kahan": "where",
        "kyun": "why",
        "kaun": "who",
        "kare": "do",
        "karen": "do",
        "hai": "is",
        "hain": "are",
        "tha": "was",
        "the": "were",
        "hoga": "will be",
        "honge": "will be",
        
        # Prepositions and conjunctions
        "ka": "of",
        "ki": "of",
        "ke": "of",
        "ko": "to",
        "se": "from",
        "me": "in",
        "mein": "in",
        "par": "on",
        "aur": "and",
        "ya": "or",
        "lekin": "but",
        "liye": "for",
        
        # Agricultural terms
        "paudha": "plant",
        "paudhe": "plants",
        "ped": "tree",
        "per": "tree",
        "patte": "leaves",
        "patta": "leaf",
        "phool": "flower",
        "phal": "fruit",
        "fasal": "crop",
        "kheti": "farming",
        "khet": "field",
        "bagaan": "garden",
        "bagicha": "orchard",
        
        # Pest and disease terms
        "keeda": "pest",
        "keet": "insect",
        "makoda": "spider",
        "sankraman": "infection",
        "failav": "spread",
        
        # Treatment and control
        "niyantran": "control",
        "rokna": "prevent",
        "bachav": "prevention",
        "suraksha": "protection",
        "chhidkav": "spray",
        "chhidakna": "to spray",
        
        # Government and schemes
        "sarkar": "government",
        "sarkari": "government",
        "yojana": "scheme",
        "sahayata": "assistance",
        "sahayta": "assistance",
        "madad": "help",
        "labh": "benefit",
        "anudan": "subsidy",
        "raashi": "amount",
        "paisa": "money",
        "rupaye": "rupees",
        
        # Farmer-related
        "kisan": "farmer",
        "kisaan": "farmer",
        "krishi": "agriculture",
        "kheti": "farming",
        
        # Actions
        "lagana": "apply",
        "dalna": "add",
        "nikalna": "remove",
        "katna": "cut",
        "todna": "break",
        "jodna": "connect",
        
        # Descriptive terms
        "accha": "good",
        "bura": "bad",
        "sahi": "correct",
        "galat": "wrong",
        "naya": "new",
        "purana": "old",
        "bada": "big",
        "chota": "small",
        "jyada": "more",
        "kam": "less",
        
        # Time-related
        "abhi": "now",
        "pehle": "before",
        "baad": "after",
        "jaldi": "quickly",
        "dhire": "slowly",
        
        # Quantity
        "kitna": "how much",
        "kitne": "how many",
        "sab": "all",
        "kuch": "some",
        "thoda": "little",
        "bahut": "very",
        "zyada": "more",
    }
    
    # Technical agricultural terms that should NOT be translated
    # (preserve English technical terms even if they appear in regional script)
    PRESERVE_TERMS = {
        "citrus", "hlb", "canker", "greening", "psyllid", "aphid", "mite",
        "huanglongbing", "tristeza", "ctv", "cbs", "melanose", "scab",
        "phytophthora", "gummosis", "acp", "scale", "whitefly", "thrips",
        "fertilizer", "pesticide", "insecticide", "fungicide", "herbicide",
        "irrigation", "pruning", "harvest", "spray", "treatment",
        "scheme", "subsidy", "eligibility", "assistance", "benefit",
        "pm", "kisan", "pmfby", "pkvy", "nmoop", "rkvy",
        "government", "farmer", "agriculture", "crop", "disease",
    }
    
    def __init__(self, enabled: bool = True):
        """
        Initialize the mixed-language normalizer.
        
        Args:
            enabled: Whether mixed-language normalization is enabled (default: True)
        """
        self.enabled = enabled
        
        # Build case-insensitive lookup for preserved terms
        self.preserve_terms_lower = {term.lower() for term in self.PRESERVE_TERMS}
        
        # Build case-insensitive lookup for regional translations
        self.regional_translations_lower = {
            key.lower(): value.lower() 
            for key, value in self.REGIONAL_TRANSLATIONS.items()
        }
        
        logger.info(
            f"MixedLanguageNormalizer initialized with {len(self.REGIONAL_TRANSLATIONS)} "
            f"translation mappings, enabled={enabled}"
        )
    
    def normalize(self, query: str) -> Tuple[str, List[Tuple[str, str]]]:
        """
        Normalize a mixed-language query to English.
        
        This method:
        1. Tokenizes the query into words
        2. Identifies technical terms to preserve
        3. Translates regional terms to English
        4. Reconstructs the normalized query
        5. Returns normalized query and list of translations made
        
        Examples:
        - "citrus me HLB bimari ka ilaj" → "citrus in HLB disease of treatment"
        - "canker ke liye government scheme" → "canker of for government scheme"
        - "psyllid control kaise kare" → "psyllid control how do"
        
        Args:
            query: Original mixed-language query
            
        Returns:
            Tuple of (normalized_query, translations_list)
            where translations_list is [(original_word, translated_word), ...]
        """
        if not self.enabled:
            logger.debug("Mixed-language normalization disabled, returning original query")
            return query, []
        
        logger.info(f"Normalizing mixed-language query: '{query[:100]}...'")
        
        # Extract words (alphanumeric sequences)
        words = re.findall(r'\b\w+\b', query)
        
        translations = []
        normalized_words = []
        
        for word in words:
            word_lower = word.lower()
            
            # Preserve technical agricultural terms (don't translate)
            if word_lower in self.preserve_terms_lower:
                normalized_words.append(word)
                logger.debug(f"Preserving technical term: '{word}'")
                continue
            
            # Check if word needs translation
            if word_lower in self.regional_translations_lower:
                translated = self.regional_translations_lower[word_lower]
                translations.append((word, translated))
                normalized_words.append(translated)
                logger.debug(f"Translated: '{word}' → '{translated}'")
            else:
                # Keep word as-is (might be English or unknown term)
                normalized_words.append(word)
        
        # Reconstruct query with normalized words
        normalized_query = ' '.join(normalized_words)
        
        if translations:
            logger.info(
                f"Made {len(translations)} translations: "
                f"{', '.join([f'{o}→{t}' for o, t in translations])}"
            )
            logger.info(f"Normalized query: '{normalized_query}'")
        else:
            logger.debug("No translations needed")
        
        return normalized_query, translations
    
    def detect_mixed_language(self, query: str) -> bool:
        """
        Detect if a query contains mixed languages (code-mixing).
        
        A query is considered mixed if it contains both:
        1. Technical English terms (from PRESERVE_TERMS)
        2. Regional language terms (from REGIONAL_TRANSLATIONS)
        
        Args:
            query: Query to analyze
            
        Returns:
            True if query appears to be code-mixed, False otherwise
        """
        words = re.findall(r'\b\w+\b', query.lower())
        
        has_english_technical = any(word in self.preserve_terms_lower for word in words)
        has_regional = any(word in self.regional_translations_lower for word in words)
        
        is_mixed = has_english_technical and has_regional
        
        if is_mixed:
            logger.info(f"Detected mixed-language query: '{query[:100]}...'")
        
        return is_mixed
    
    def get_language_segments(self, query: str) -> List[Dict[str, str]]:
        """
        Identify language segments in a mixed query.
        
        Segments the query into English and regional language parts.
        
        Args:
            query: Mixed-language query
            
        Returns:
            List of segments with language labels:
            [{"text": "citrus", "language": "english"},
             {"text": "me", "language": "regional"},
             {"text": "HLB", "language": "english"},
             {"text": "bimari", "language": "regional"}]
        """
        words = re.findall(r'\b\w+\b', query)
        segments = []
        
        for word in words:
            word_lower = word.lower()
            
            if word_lower in self.preserve_terms_lower:
                segments.append({"text": word, "language": "english"})
            elif word_lower in self.regional_translations_lower:
                segments.append({"text": word, "language": "regional"})
            else:
                # Unknown - assume English
                segments.append({"text": word, "language": "english"})
        
        return segments
    
    def add_translation(self, regional_term: str, english_term: str):
        """
        Add a new translation mapping.
        
        Args:
            regional_term: Regional language term
            english_term: English translation
        """
        self.REGIONAL_TRANSLATIONS[regional_term] = english_term
        self.regional_translations_lower[regional_term.lower()] = english_term.lower()
        logger.info(f"Added translation: '{regional_term}' → '{english_term}'")
    
    def add_preserve_term(self, term: str):
        """
        Add a new technical term to preserve (not translate).
        
        Args:
            term: Technical term to preserve
        """
        self.PRESERVE_TERMS.add(term)
        self.preserve_terms_lower.add(term.lower())
        logger.info(f"Added preserve term: '{term}'")
    
    def get_statistics(self) -> Dict[str, any]:
        """
        Get statistics about the normalizer.
        
        Returns:
            Dictionary with statistics
        """
        return {
            "enabled": self.enabled,
            "translation_mappings": len(self.REGIONAL_TRANSLATIONS),
            "preserve_terms": len(self.PRESERVE_TERMS),
            "supported_languages": ["English", "Hindi", "Urdu (transliterated)"]
        }


def normalize_mixed_query(query: str, enabled: bool = True) -> str:
    """
    Convenience function to normalize a mixed-language query.
    
    Args:
        query: Mixed-language query
        enabled: Whether normalization is enabled
        
    Returns:
        Normalized query in English
    """
    normalizer = MixedLanguageNormalizer(enabled=enabled)
    normalized, _ = normalizer.normalize(query)
    return normalized
