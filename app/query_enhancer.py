"""
Query Enhancer with Synonym Expansion and Spell Correction
Expands queries with agricultural domain synonyms and corrects spelling errors.
Task 18.4: Implement Query Expansion with Synonyms
Task 18.5: Implement Spell Correction
"""

import logging
import re
from typing import List, Dict, Set, Tuple
from spellchecker import SpellChecker

logger = logging.getLogger(__name__)


class QueryEnhancer:
    """
    Query enhancer that expands queries with agricultural domain synonyms and corrects spelling.
    
    This class provides:
    - Agricultural domain synonym dictionary
    - Common abbreviation mapping (e.g., "HLB" → "Huanglongbing, Citrus Greening")
    - Disease synonym mapping (e.g., "Canker" → "Citrus Canker, Bacterial Canker")
    - Query expansion that adds synonyms to original query
    - Spell correction for common typos (e.g., "citris" → "citrus")
    - Configurable expansion and correction via environment variables
    
    Task 18.4: Implement Query Expansion with Synonyms
    - Better retrieval coverage through synonym expansion
    - Improved recall for queries with abbreviations or informal terms
    
    Task 18.5: Implement Spell Correction
    - Handle farmer typos and colloquial language
    - Correct common misspellings before processing
    """
    
    # Agricultural domain synonym dictionary
    SYNONYM_DICT = {
        # Disease abbreviations and common names
        "hlb": ["huanglongbing", "citrus greening", "citrus greening disease", "yellow dragon disease"],
        "huanglongbing": ["hlb", "citrus greening", "citrus greening disease"],
        "citrus greening": ["hlb", "huanglongbing", "citrus greening disease"],
        
        # Citrus Canker
        "canker": ["citrus canker", "bacterial canker", "xanthomonas canker"],
        "citrus canker": ["canker", "bacterial canker", "xanthomonas canker"],
        
        # Citrus Tristeza Virus
        "ctv": ["citrus tristeza virus", "tristeza", "quick decline"],
        "tristeza": ["citrus tristeza virus", "ctv", "quick decline"],
        "citrus tristeza virus": ["ctv", "tristeza", "quick decline"],
        
        # Citrus Black Spot
        "cbs": ["citrus black spot", "black spot", "guignardia citricarpa"],
        "black spot": ["citrus black spot", "cbs", "guignardia citricarpa"],
        "citrus black spot": ["cbs", "black spot"],
        
        # Phytophthora (Root Rot)
        "root rot": ["phytophthora", "foot rot", "gummosis", "brown rot"],
        "phytophthora": ["root rot", "foot rot", "gummosis"],
        "gummosis": ["phytophthora", "root rot", "foot rot"],
        
        # Citrus Scab
        "scab": ["citrus scab", "elsinoe fawcettii"],
        "citrus scab": ["scab", "elsinoe fawcettii"],
        
        # Melanose
        "melanose": ["citrus melanose", "diaporthe citri"],
        "citrus melanose": ["melanose", "diaporthe citri"],
        
        # Pests
        "psyllid": ["asian citrus psyllid", "acp", "diaphorina citri"],
        "acp": ["asian citrus psyllid", "psyllid", "diaphorina citri"],
        "asian citrus psyllid": ["acp", "psyllid", "diaphorina citri"],
        
        "aphid": ["aphids", "citrus aphid", "aphis spiraecola"],
        "aphids": ["aphid", "citrus aphid"],
        
        "mite": ["citrus rust mite", "spider mite", "citrus red mite"],
        "rust mite": ["citrus rust mite", "mite"],
        
        "scale": ["scale insects", "armored scale", "soft scale"],
        "scale insects": ["scale", "armored scale", "soft scale"],
        
        # Government schemes
        "pm kisan": ["pm-kisan", "pradhan mantri kisan samman nidhi", "kisan samman nidhi"],
        "pmkisan": ["pm-kisan", "pm kisan", "pradhan mantri kisan samman nidhi"],
        "pm-kisan": ["pmkisan", "pm kisan", "pradhan mantri kisan samman nidhi"],
        
        "pkvy": ["paramparagat krishi vikas yojana", "organic farming scheme"],
        "paramparagat krishi vikas yojana": ["pkvy", "organic farming scheme"],
        
        "pmfby": ["pradhan mantri fasal bima yojana", "crop insurance scheme"],
        "pradhan mantri fasal bima yojana": ["pmfby", "crop insurance scheme"],
        "crop insurance": ["pmfby", "pradhan mantri fasal bima yojana"],
        
        "nmoop": ["national mission on oilseeds and oil palm", "oilseed mission"],
        "national mission on oilseeds and oil palm": ["nmoop", "oilseed mission"],
        
        # General agricultural terms
        "fertilizer": ["fertiliser", "manure", "nutrients", "plant food"],
        "fertiliser": ["fertilizer", "manure", "nutrients"],
        "manure": ["fertilizer", "fertiliser", "organic fertilizer"],
        
        "pesticide": ["insecticide", "fungicide", "herbicide", "plant protection"],
        "insecticide": ["pesticide", "bug spray", "insect control"],
        "fungicide": ["pesticide", "disease control", "anti-fungal"],
        
        "irrigation": ["watering", "water management", "drip irrigation"],
        "watering": ["irrigation", "water management"],
        
        "pruning": ["trimming", "cutting", "tree maintenance"],
        "trimming": ["pruning", "cutting"],
        
        "harvest": ["harvesting", "picking", "crop collection"],
        "harvesting": ["harvest", "picking", "crop collection"],
        
        # Citrus varieties
        "orange": ["oranges", "citrus sinensis", "sweet orange"],
        "oranges": ["orange", "citrus sinensis"],
        
        "lemon": ["lemons", "citrus limon", "nimbu"],
        "lemons": ["lemon", "citrus limon"],
        
        "lime": ["limes", "citrus aurantifolia", "kagzi nimbu"],
        "limes": ["lime", "citrus aurantifolia"],
        
        "mandarin": ["mandarins", "citrus reticulata", "tangerine"],
        "mandarins": ["mandarin", "citrus reticulata", "tangerine"],
        
        "grapefruit": ["citrus paradisi", "chakotara"],
        
        # Symptoms and signs
        "yellowing": ["chlorosis", "yellow leaves", "leaf yellowing"],
        "chlorosis": ["yellowing", "yellow leaves", "nutrient deficiency"],
        
        "wilting": ["wilt", "drooping", "plant stress"],
        "wilt": ["wilting", "drooping"],
        
        "spots": ["lesions", "marks", "blemishes", "discoloration"],
        "lesions": ["spots", "marks", "blemishes"],
        
        "defoliation": ["leaf drop", "leaf fall", "premature leaf loss"],
        "leaf drop": ["defoliation", "leaf fall"],
    }
    
    def __init__(self, enabled: bool = True, max_synonyms: int = 3, spell_correction_enabled: bool = True, domain_spell_correction_enabled: bool = True):
        """
        Initialize the query enhancer.
        
        Args:
            enabled: Whether query expansion is enabled (default: True)
            max_synonyms: Maximum number of synonyms to add per term (default: 3)
            spell_correction_enabled: Whether spell correction is enabled (default: True)
            domain_spell_correction_enabled: Whether domain-specific spell correction is enabled (default: True, Task 37.2)
        """
        self.enabled = enabled
        self.max_synonyms = max_synonyms
        self.spell_correction_enabled = spell_correction_enabled
        self.domain_spell_correction_enabled = domain_spell_correction_enabled
        
        # Build reverse index for faster lookup
        self._build_reverse_index()
        
        # Build agricultural domain dictionary for spell correction
        self._build_spell_correction_dictionary()
        
        logger.info(
            f"QueryEnhancer initialized with {len(self.SYNONYM_DICT)} base terms, "
            f"enabled={enabled}, max_synonyms={max_synonyms}, "
            f"spell_correction={'enabled' if spell_correction_enabled else 'disabled'}, "
            f"domain_spell_correction={'enabled' if domain_spell_correction_enabled else 'disabled'}"
        )
    
    def _build_reverse_index(self):
        """
        Build reverse index for faster synonym lookup.
        
        This creates a mapping from each term (including synonyms) to all related terms.
        """
        self.reverse_index: Dict[str, Set[str]] = {}
        
        for term, synonyms in self.SYNONYM_DICT.items():
            # Add term to its own entry
            if term not in self.reverse_index:
                self.reverse_index[term] = set()
            
            # Add all synonyms to the term's entry
            self.reverse_index[term].update(synonyms)
            
            # Add term to each synonym's entry
            for synonym in synonyms:
                if synonym not in self.reverse_index:
                    self.reverse_index[synonym] = set()
                self.reverse_index[synonym].add(term)
                # Add other synonyms too
                self.reverse_index[synonym].update(s for s in synonyms if s != synonym)
        
        logger.info(f"Built reverse index with {len(self.reverse_index)} terms")
    
    def _build_spell_correction_dictionary(self):
        """
        Build agricultural domain dictionary for spell correction using pyspellchecker.
        
        This creates a comprehensive list of correctly spelled agricultural terms
        that can be used for spell checking and correction.
        
        Task 37.2: Enhanced with domain-specific spell correction
        - Citrus-specific terms: citrus, canker, greening, psyllid
        - Scheme-related terms: subsidy, scheme, eligibility, assistance
        - Common misspellings mapped to correct terms
        - Transliteration error handling
        """
        # Initialize spell checker
        self.spell_checker = SpellChecker()
        
        # Start with all terms from synonym dictionary
        agricultural_terms = set()
        
        # Add all terms and synonyms
        for term, synonyms in self.SYNONYM_DICT.items():
            # Add individual words from multi-word terms
            agricultural_terms.update(term.split())
            for synonym in synonyms:
                agricultural_terms.update(synonym.split())
        
        # Add common agricultural terms
        common_terms = [
            # Citrus terms (explicit to avoid partial matches) - Task 37.2
            "citrus", "citri", "orange", "oranges", "lemon", "lemons", "lime", "limes",
            "mandarin", "mandarins", "grapefruit", "tangerine", "tangerines",
            "fruit", "fruits", "tree", "trees", "grove", "groves", "orchard", "orchards", "plantation",
            
            # Disease terms - Task 37.2: Enhanced with citrus-specific diseases
            "disease", "diseases", "infection", "infections", "pathogen", "pathogens",
            "bacteria", "bacterial", "virus", "viral", "fungus", "fungi", "fungal",
            "symptom", "symptoms", "treatment", "treatments", "control", "prevention", "cure",
            "spread", "spreading", "infected", "contaminated", "contamination",
            "canker", "greening", "huanglongbing", "tristeza", "melanose", "scab",
            "gummosis", "phytophthora",
            
            # Pest terms - Task 37.2: Enhanced with citrus-specific pests
            "pest", "pests", "insect", "insects", "bug", "bugs", "mite", "mites",
            "infestation", "infestations", "damage", "feeding", "larvae", "nymph", "nymphs", "adult", "adults",
            "psyllid", "aphid", "aphids", "scale", "whitefly", "thrips",
            
            # Plant parts
            "leaf", "leaves", "stem", "stems", "root", "roots", "branch", "branches",
            "flower", "flowers", "blossom", "blossoms", "bark", "twig", "twigs",
            
            # Symptoms
            "yellow", "yellowing", "brown", "browning", "black", "blackening",
            "spot", "spots", "lesion", "lesions", "wilt", "wilting", "rot", "rotting",
            "drop", "dropping", "curl", "curling", "deformed", "stunted", "chlorosis",
            
            # Agricultural practices
            "spray", "spraying", "sprayed", "prune", "pruning", "pruned",
            "fertilize", "fertilizer", "fertilizers", "fertiliser", "fertilising",
            "irrigate", "irrigation", "irrigating", "water", "watering", "watered",
            "harvest", "harvesting", "harvested", "plant", "planting", "planted",
            "grow", "growing", "grown", "cultivate", "cultivation", "cultivating",
            
            # Government scheme terms - Task 37.2: Enhanced scheme-related terms
            "scheme", "schemes", "subsidy", "subsidies", "benefit", "benefits",
            "farmer", "farmers", "agriculture", "agricultural", "government",
            "eligibility", "eligible", "apply", "application", "applications", "registration",
            "payment", "payments", "support", "assistance", "grant", "grants",
            "financial", "aid", "compensation", "reimbursement",
            
            # Indian agricultural terms
            "kisan", "pradhan", "mantri", "yojana", "krishi", "fasal", "bima",
            "samman", "nidhi", "paramparagat", "vikas", "organic", "mission",
            "nimbu", "kagzi",
        ]
        
        agricultural_terms.update(common_terms)
        
        # Task 37.2: Build domain-specific misspelling correction dictionary
        # This maps common misspellings to their correct forms
        self.domain_misspellings = {
            # Citrus-specific misspellings
            "sitrus": "citrus",
            "sitras": "citrus",
            "cytrus": "citrus",
            "sytrus": "citrus",
            "citris": "citrus",
            "citruss": "citrus",
            
            # Canker misspellings
            "kanker": "canker",
            "cancker": "canker",
            "cankr": "canker",
            "kankr": "canker",
            
            # Greening misspellings
            "grining": "greening",
            "greening": "greening",
            "grenning": "greening",
            "grening": "greening",
            
            # Psyllid misspellings
            "psylid": "psyllid",
            "psylid": "psyllid",
            "silid": "psyllid",
            "psylid": "psyllid",
            "psylid": "psyllid",
            "psylid": "psyllid",
            
            # Scheme-related misspellings
            "subsidy": "subsidy",
            "subsidy": "subsidy",
            "subsidy": "subsidy",
            "sceme": "scheme",
            "sheme": "scheme",
            "skeme": "scheme",
            
            # Eligibility misspellings
            "eligibilty": "eligibility",
            "eligibilty": "eligibility",
            "eligibilty": "eligibility",
            "eligibilty": "eligibility",
            
            # Assistance misspellings
            "assistence": "assistance",
            "assistanse": "assistance",
            "asistance": "assistance",
            
            # Other common agricultural term misspellings
            "fertlizer": "fertilizer",
            "fertiliser": "fertilizer",
            "fertliser": "fertilizer",
            "pestcide": "pesticide",
            "pestiside": "pesticide",
            "irriation": "irrigation",
            "irrigaton": "irrigation",
            "prunning": "pruning",
            "pruning": "pruning",
            "yelling": "yellowing",
            "yelloing": "yellowing",
        }
        
        # Add correct forms from misspelling dictionary to agricultural terms
        agricultural_terms.update(self.domain_misspellings.values())
        
        # Remove empty strings and very short words (< 2 chars)
        agricultural_terms = {word.lower() for word in agricultural_terms if len(word) >= 2}
        
        # Add agricultural terms to spell checker's known words
        self.spell_checker.word_frequency.load_words(agricultural_terms)
        
        logger.info(
            f"Built spell correction dictionary with {len(agricultural_terms)} agricultural terms "
            f"and {len(self.domain_misspellings)} domain-specific misspelling mappings"
        )
    
    def correct_spelling(self, query: str) -> Tuple[str, List[Tuple[str, str]]]:
        """
        Correct spelling errors in query using pyspellchecker with agricultural domain dictionary.
        
        This method:
        1. Tokenizes the query into words
        2. Checks each word against domain-specific misspellings first (Task 37.2)
        3. Falls back to agricultural dictionary for other words
        4. Suggests corrections for misspelled words
        5. Returns corrected query and list of corrections made
        
        Task 37.2: Enhanced with domain-specific spell correction
        - Prioritizes domain-specific misspellings (citrus, canker, greening, psyllid, etc.)
        - Uses edit distance algorithm with domain term priority
        - Handles transliteration errors (sitras → citrus, grining → greening)
        
        Args:
            query: Original query string
            
        Returns:
            Tuple of (corrected_query, corrections_list)
            where corrections_list is [(original_word, corrected_word), ...]
        """
        if not self.spell_correction_enabled:
            logger.debug("Spell correction disabled, returning original query")
            return query, []
        
        logger.info(f"Checking spelling for query: '{query[:100]}...'")
        
        # Extract words (alphanumeric sequences)
        words = re.findall(r'\b\w+\b', query)
        
        corrections = []
        corrected_query = query
        
        for word in words:
            word_lower = word.lower()
            
            # Skip very short words (likely correct or abbreviations)
            if len(word_lower) <= 2:
                continue
            
            # Task 37.2: Check domain-specific misspellings first (highest priority)
            if self.domain_spell_correction_enabled and word_lower in self.domain_misspellings:
                correction = self.domain_misspellings[word_lower]
                corrections.append((word, correction))
                # Replace in query (case-insensitive)
                corrected_query = re.sub(
                    r'\b' + re.escape(word) + r'\b',
                    correction,
                    corrected_query,
                    flags=re.IGNORECASE
                )
                logger.info(f"Domain-specific correction: '{word}' → '{correction}'")
                continue
            
            # Skip if word is already correct in agricultural dictionary
            if word_lower in self.spell_checker:
                continue
            
            # Get correction suggestion from spell checker
            correction = self.spell_checker.correction(word_lower)
            
            if correction and correction != word_lower:
                corrections.append((word, correction))
                # Replace in query (case-insensitive)
                corrected_query = re.sub(
                    r'\b' + re.escape(word) + r'\b',
                    correction,
                    corrected_query,
                    flags=re.IGNORECASE
                )
                logger.info(f"Spell checker correction: '{word}' → '{correction}'")
        
        if corrections:
            logger.info(
                f"Made {len(corrections)} spelling corrections: "
                f"{', '.join([f'{o}→{c}' for o, c in corrections])}"
            )
        else:
            logger.debug("No spelling corrections needed")
        
        return corrected_query, corrections
    
    def expand_query(self, query: str, apply_spell_correction: bool = True) -> str:
        """
        Expand query with synonyms from agricultural domain.
        
        This method:
        1. Optionally corrects spelling errors
        2. Tokenizes the query into words
        3. Identifies terms that have synonyms in the dictionary
        4. Adds relevant synonyms to the query
        5. Returns expanded query with original + synonyms
        
        Args:
            query: Original query string
            apply_spell_correction: Whether to apply spell correction first (default: True)
            
        Returns:
            Expanded query string with synonyms added
        """
        if not self.enabled:
            logger.debug("Query expansion disabled, returning original query")
            return query
        
        # Apply spell correction first if enabled
        if apply_spell_correction and self.spell_correction_enabled:
            query, corrections = self.correct_spelling(query)
            if corrections:
                logger.info(f"Applied spell corrections before expansion: {corrections}")
        
        logger.info(f"Expanding query: '{query[:100]}...'")
        
        # Normalize query to lowercase for matching
        query_lower = query.lower()
        
        # Extract words (alphanumeric sequences)
        words = re.findall(r'\b\w+\b', query_lower)
        
        # Also check for multi-word phrases (2-3 words)
        phrases = self._extract_phrases(query_lower)
        
        # Collect all terms to check (phrases first, then words)
        terms_to_check = phrases + words
        
        # Find synonyms for each term
        synonyms_to_add = set()
        matched_terms = set()
        
        for term in terms_to_check:
            if term in self.reverse_index and term not in matched_terms:
                # Get synonyms for this term
                term_synonyms = list(self.reverse_index[term])
                
                # Limit number of synonyms
                term_synonyms = term_synonyms[:self.max_synonyms]
                
                synonyms_to_add.update(term_synonyms)
                matched_terms.add(term)
                
                logger.debug(f"Found synonyms for '{term}': {term_synonyms}")
        
        # Build expanded query
        if synonyms_to_add:
            # Remove synonyms that are already in the original query
            synonyms_to_add = {s for s in synonyms_to_add if s not in query_lower}
            
            if synonyms_to_add:
                expanded_query = f"{query} {' '.join(synonyms_to_add)}"
                logger.info(
                    f"Expanded query with {len(synonyms_to_add)} synonyms: "
                    f"'{expanded_query[:150]}...'"
                )
                return expanded_query
        
        logger.debug("No synonyms found, returning original query")
        return query
    
    def _extract_phrases(self, text: str) -> List[str]:
        """
        Extract multi-word phrases from text (2-3 words).
        
        Args:
            text: Input text (should be lowercase)
            
        Returns:
            List of phrases found in text
        """
        words = re.findall(r'\b\w+\b', text)
        phrases = []
        
        # Extract 2-word phrases
        for i in range(len(words) - 1):
            phrase = f"{words[i]} {words[i+1]}"
            if phrase in self.reverse_index:
                phrases.append(phrase)
        
        # Extract 3-word phrases
        for i in range(len(words) - 2):
            phrase = f"{words[i]} {words[i+1]} {words[i+2]}"
            if phrase in self.reverse_index:
                phrases.append(phrase)
        
        return phrases
    
    def get_synonyms(self, term: str) -> List[str]:
        """
        Get synonyms for a specific term.
        
        Args:
            term: Term to get synonyms for
            
        Returns:
            List of synonyms for the term
        """
        term_lower = term.lower()
        if term_lower in self.reverse_index:
            return list(self.reverse_index[term_lower])
        return []
    
    def has_synonyms(self, term: str) -> bool:
        """
        Check if a term has synonyms in the dictionary.
        
        Args:
            term: Term to check
            
        Returns:
            True if term has synonyms, False otherwise
        """
        return term.lower() in self.reverse_index
    
    def get_statistics(self) -> Dict[str, any]:
        """
        Get statistics about the synonym dictionary and spell correction.
        
        Returns:
            Dictionary with statistics
        """
        total_terms = len(self.reverse_index)
        total_synonyms = sum(len(synonyms) for synonyms in self.reverse_index.values())
        avg_synonyms = total_synonyms / total_terms if total_terms > 0 else 0
        
        return {
            "enabled": self.enabled,
            "total_terms": total_terms,
            "total_synonyms": total_synonyms,
            "avg_synonyms_per_term": round(avg_synonyms, 2),
            "max_synonyms": self.max_synonyms,
            "base_dictionary_size": len(self.SYNONYM_DICT),
            "spell_correction_enabled": self.spell_correction_enabled,
            "domain_spell_correction_enabled": self.domain_spell_correction_enabled,  # Task 37.2
            "domain_misspellings_count": len(self.domain_misspellings) if hasattr(self, 'domain_misspellings') else 0,  # Task 37.2
            "spell_dict_size": len(self.spell_checker.word_frequency.dictionary) if hasattr(self, 'spell_checker') else 0
        }
