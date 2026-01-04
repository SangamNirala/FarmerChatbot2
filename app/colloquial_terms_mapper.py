"""
Colloquial Terms Mapper for Agricultural Chatbot

This module provides mapping between colloquial/abbreviated agricultural terms
and their formal equivalents to improve query understanding and retrieval.
"""

from typing import Dict, List, Optional, Tuple
from enum import Enum


class TermContext(str, Enum):
    """Context categories for colloquial terms"""
    DISEASE = "disease"
    PEST = "pest"
    SCHEME = "scheme"
    GENERAL = "general"
    TREATMENT = "treatment"
    SYMPTOM = "symptom"


class ColloquialTermsMapper:
    """
    Maps colloquial, abbreviated, and regional agricultural terms to their
    formal equivalents for improved query understanding.
    
    Supports:
    - Disease abbreviations (HLB, CTV, etc.)
    - Common names (canker, greening, etc.)
    - Regional/Hindi terms (bimari, dawa, etc.)
    - Pest names (psyllid, leafminer, etc.)
    - Scheme abbreviations (PM-KISAN, PMFBY, etc.)
    - Bidirectional mapping (English ↔ transliterated terms)
    """
    
    def __init__(self):
        """Initialize the colloquial terms dictionary"""
        self._initialize_disease_terms()
        self._initialize_pest_terms()
        self._initialize_scheme_terms()
        self._initialize_regional_terms()
        self._initialize_treatment_terms()
        self._initialize_symptom_terms()
        
    def _initialize_disease_terms(self):
        """Initialize disease-related colloquial terms"""
        self.disease_terms: Dict[str, Tuple[str, TermContext]] = {
            # HLB / Citrus Greening
            "hlb": ("Huanglongbing, Citrus Greening Disease, Yellow Dragon Disease", TermContext.DISEASE),
            "greening": ("Citrus Greening Disease, Huanglongbing, HLB", TermContext.DISEASE),
            "yellow dragon": ("Yellow Dragon Disease, Huanglongbing, HLB, Citrus Greening", TermContext.DISEASE),
            "huanglongbing": ("HLB, Citrus Greening Disease, Yellow Dragon Disease", TermContext.DISEASE),
            
            # Citrus Canker
            "canker": ("Citrus Canker, Bacterial Canker, Xanthomonas citri", TermContext.DISEASE),
            "bacterial canker": ("Citrus Canker, Canker Disease", TermContext.DISEASE),
            
            # Citrus Tristeza Virus
            "ctv": ("Citrus Tristeza Virus, Tristeza, Quick Decline", TermContext.DISEASE),
            "tristeza": ("Citrus Tristeza Virus, CTV, Quick Decline", TermContext.DISEASE),
            "quick decline": ("Quick Decline Disease, Citrus Tristeza Virus, CTV", TermContext.DISEASE),
            
            # Other Citrus Diseases
            "melanose": ("Citrus Melanose, Diaporthe citri", TermContext.DISEASE),
            "greasy spot": ("Greasy Spot Disease, Mycosphaerella citri", TermContext.DISEASE),
            "scab": ("Citrus Scab, Elsinoe fawcettii", TermContext.DISEASE),
            "black spot": ("Citrus Black Spot, Phyllosticta citricarpa", TermContext.DISEASE),
            "anthracnose": ("Anthracnose Disease, Colletotrichum", TermContext.DISEASE),
            "root rot": ("Root Rot Disease, Phytophthora", TermContext.DISEASE),
            "gummosis": ("Gummosis, Foot Rot, Phytophthora", TermContext.DISEASE),
            "sooty mold": ("Sooty Mold, Black Mold", TermContext.DISEASE),
            
            # Common misspellings
            "grining": ("Greening, Citrus Greening Disease, HLB", TermContext.DISEASE),
            "kanker": ("Canker, Citrus Canker", TermContext.DISEASE),
            "melanosis": ("Melanose, Citrus Melanose", TermContext.DISEASE),
        }
        
    def _initialize_pest_terms(self):
        """Initialize pest-related colloquial terms"""
        self.pest_terms: Dict[str, Tuple[str, TermContext]] = {
            # Asian Citrus Psyllid
            "psyllid": ("Asian Citrus Psyllid, ACP, Citrus Psyllid, Diaphorina citri", TermContext.PEST),
            "acp": ("Asian Citrus Psyllid, Psyllid, Diaphorina citri", TermContext.PEST),
            "citrus psyllid": ("Asian Citrus Psyllid, ACP, Psyllid", TermContext.PEST),
            
            # Leafminer
            "leafminer": ("Citrus Leafminer, Phyllocnistis citrella", TermContext.PEST),
            "citrus leafminer": ("Leafminer, Phyllocnistis citrella", TermContext.PEST),
            
            # Mites
            "mites": ("Citrus Mites, Spider Mites, Rust Mites", TermContext.PEST),
            "rust mite": ("Citrus Rust Mite, Phyllocoptruta oleivora", TermContext.PEST),
            "spider mite": ("Citrus Spider Mite, Red Spider Mite", TermContext.PEST),
            
            # Scale Insects
            "scale": ("Scale Insects, Armored Scale, Soft Scale", TermContext.PEST),
            "scale insects": ("Scale, Armored Scale, Soft Scale", TermContext.PEST),
            
            # Aphids
            "aphids": ("Citrus Aphids, Plant Lice", TermContext.PEST),
            "plant lice": ("Aphids, Citrus Aphids", TermContext.PEST),
            
            # Whitefly
            "whitefly": ("Citrus Whitefly, Dialeurodes citri", TermContext.PEST),
            "white fly": ("Whitefly, Citrus Whitefly", TermContext.PEST),
            
            # Common misspellings
            "psylid": ("Psyllid, Asian Citrus Psyllid, ACP", TermContext.PEST),
            "psylids": ("Psyllids, Asian Citrus Psyllid, ACP", TermContext.PEST),
            "leafminner": ("Leafminer, Citrus Leafminer", TermContext.PEST),
        }
        
    def _initialize_scheme_terms(self):
        """Initialize government scheme abbreviations"""
        self.scheme_terms: Dict[str, Tuple[str, TermContext]] = {
            # Major Agricultural Schemes
            "pm-kisan": ("Pradhan Mantri Kisan Samman Nidhi, PM-KISAN Scheme", TermContext.SCHEME),
            "pmkisan": ("Pradhan Mantri Kisan Samman Nidhi, PM-KISAN Scheme", TermContext.SCHEME),
            "pm kisan": ("Pradhan Mantri Kisan Samman Nidhi, PM-KISAN Scheme", TermContext.SCHEME),
            
            "pmfby": ("Pradhan Mantri Fasal Bima Yojana, PM Crop Insurance Scheme", TermContext.SCHEME),
            "pm-fby": ("Pradhan Mantri Fasal Bima Yojana, PMFBY, Crop Insurance", TermContext.SCHEME),
            "fasal bima": ("Pradhan Mantri Fasal Bima Yojana, PMFBY, Crop Insurance", TermContext.SCHEME),
            
            "pmksy": ("Pradhan Mantri Krishi Sinchai Yojana, PM Irrigation Scheme", TermContext.SCHEME),
            "pm-ksy": ("Pradhan Mantri Krishi Sinchai Yojana, PMKSY, Irrigation Scheme", TermContext.SCHEME),
            
            "rkvy": ("Rashtriya Krishi Vikas Yojana, National Agriculture Development Scheme", TermContext.SCHEME),
            "rashtriya krishi vikas yojana": ("RKVY, National Agriculture Development Scheme", TermContext.SCHEME),
            
            "nhm": ("National Horticulture Mission, Horticulture Development Scheme", TermContext.SCHEME),
            "national horticulture mission": ("NHM, Horticulture Development Scheme", TermContext.SCHEME),
            
            "midh": ("Mission for Integrated Development of Horticulture, MIDH Scheme", TermContext.SCHEME),
            
            "pkvy": ("Paramparagat Krishi Vikas Yojana, Organic Farming Scheme", TermContext.SCHEME),
            
            # Common terms
            "subsidy": ("Government Subsidy, Financial Assistance, Agricultural Support", TermContext.SCHEME),
            "yojana": ("Scheme, Government Scheme, Yojana", TermContext.SCHEME),
            "scheme": ("Government Scheme, Yojana, Agricultural Scheme", TermContext.SCHEME),
        }
        
    def _initialize_regional_terms(self):
        """Initialize regional/Hindi transliterated terms"""
        self.regional_terms: Dict[str, Tuple[str, TermContext]] = {
            # Disease-related Hindi terms
            "bimari": ("disease, illness, infection", TermContext.GENERAL),
            "rog": ("disease, ailment, sickness", TermContext.GENERAL),
            "beemari": ("disease, illness, infection", TermContext.GENERAL),
            
            # Pest-related Hindi terms
            "keeda": ("pest, insect, bug", TermContext.GENERAL),
            "keet": ("pest, insect", TermContext.GENERAL),
            "keede": ("pests, insects, bugs", TermContext.GENERAL),
            
            # Treatment-related Hindi terms
            "dawa": ("medicine, pesticide, treatment", TermContext.TREATMENT),
            "dawai": ("medicine, pesticide, treatment", TermContext.TREATMENT),
            "ilaj": ("treatment, cure, remedy", TermContext.TREATMENT),
            "upchar": ("remedy, treatment, cure", TermContext.TREATMENT),
            "upay": ("solution, remedy, method", TermContext.TREATMENT),
            
            # Symptom-related Hindi terms
            "lakshan": ("symptoms, signs, indicators", TermContext.SYMPTOM),
            "nidan": ("diagnosis, identification", TermContext.SYMPTOM),
            "pehchan": ("identification, recognition", TermContext.SYMPTOM),
            
            # Control-related Hindi terms
            "niyantran": ("control, management", TermContext.TREATMENT),
            "rokthaam": ("prevention, control", TermContext.TREATMENT),
            "bachav": ("prevention, protection", TermContext.TREATMENT),
            
            # General agricultural terms
            "fasal": ("crop, harvest", TermContext.GENERAL),
            "kheti": ("farming, agriculture, cultivation", TermContext.GENERAL),
            "kisan": ("farmer, agriculturist", TermContext.GENERAL),
            "paudha": ("plant, sapling", TermContext.GENERAL),
            "ped": ("tree, plant", TermContext.GENERAL),
            "patta": ("leaf, leaves", TermContext.GENERAL),
            "phal": ("fruit, produce", TermContext.GENERAL),
            
            # Action verbs in Hindi
            "kaise kare": ("how to do, methods, ways", TermContext.GENERAL),
            "kya kare": ("what to do, actions", TermContext.GENERAL),
            "batao": ("tell me, explain, inform", TermContext.GENERAL),
            "bataye": ("please tell, please explain", TermContext.GENERAL),
            
            # Common misspellings of transliterations
            "beemari": ("disease, illness, bimari", TermContext.GENERAL),
            "kida": ("pest, insect, keeda", TermContext.GENERAL),
            "dava": ("medicine, pesticide, dawa", TermContext.TREATMENT),
        }
        
    def _initialize_treatment_terms(self):
        """Initialize treatment-related colloquial terms"""
        self.treatment_terms: Dict[str, Tuple[str, TermContext]] = {
            # Pesticide types
            "spray": ("pesticide spray, insecticide, fungicide", TermContext.TREATMENT),
            "insecticide": ("insect control pesticide, bug spray", TermContext.TREATMENT),
            "fungicide": ("fungus control pesticide, anti-fungal spray", TermContext.TREATMENT),
            "bactericide": ("bacterial control pesticide, antibacterial", TermContext.TREATMENT),
            
            # Application methods
            "foliar spray": ("leaf spray, foliar application", TermContext.TREATMENT),
            "soil drench": ("soil application, root zone treatment", TermContext.TREATMENT),
            
            # Control methods
            "ipm": ("Integrated Pest Management, IPM Strategy", TermContext.TREATMENT),
            "biological control": ("bio-control, natural pest control", TermContext.TREATMENT),
            "chemical control": ("pesticide control, chemical treatment", TermContext.TREATMENT),
            
            # Common misspellings
            "pesticide": ("pesticide, pest control chemical", TermContext.TREATMENT),
            "fungacide": ("fungicide, anti-fungal pesticide", TermContext.TREATMENT),
        }
        
    def _initialize_symptom_terms(self):
        """Initialize symptom-related colloquial terms"""
        self.symptom_terms: Dict[str, Tuple[str, TermContext]] = {
            # Leaf symptoms
            "yellowing": ("leaf yellowing, chlorosis, yellow leaves", TermContext.SYMPTOM),
            "wilting": ("plant wilting, drooping, sagging", TermContext.SYMPTOM),
            "spots": ("leaf spots, lesions, marks", TermContext.SYMPTOM),
            "curling": ("leaf curling, leaf curl, twisted leaves", TermContext.SYMPTOM),
            
            # Fruit symptoms
            "fruit drop": ("premature fruit drop, fruit fall", TermContext.SYMPTOM),
            "deformed fruit": ("misshapen fruit, abnormal fruit", TermContext.SYMPTOM),
            
            # General symptoms
            "stunted growth": ("poor growth, reduced growth, dwarfing", TermContext.SYMPTOM),
            "dieback": ("branch dieback, twig death", TermContext.SYMPTOM),
        }
    
    def map_term(self, term: str) -> Optional[Tuple[str, TermContext]]:
        """
        Map a colloquial term to its formal equivalent(s).
        
        Args:
            term: Colloquial or abbreviated term (case-insensitive)
            
        Returns:
            Tuple of (formal_terms, context) or None if not found
        """
        term_lower = term.lower().strip()
        
        # Search in all dictionaries
        for term_dict in [
            self.disease_terms,
            self.pest_terms,
            self.scheme_terms,
            self.regional_terms,
            self.treatment_terms,
            self.symptom_terms
        ]:
            if term_lower in term_dict:
                return term_dict[term_lower]
        
        return None
    
    def expand_query(self, query: str) -> str:
        """
        Expand colloquial terms in a query to include formal equivalents.
        
        Args:
            query: Original query text
            
        Returns:
            Expanded query with formal terms added
        """
        words = query.split()
        expanded_terms = []
        
        for word in words:
            # Clean word (remove punctuation)
            clean_word = word.strip('.,!?;:')
            
            # Try to map the term
            mapping = self.map_term(clean_word)
            
            if mapping:
                formal_terms, context = mapping
                # Add original word and formal equivalents
                expanded_terms.append(f"{word} {formal_terms}")
            else:
                # Keep original word
                expanded_terms.append(word)
        
        return " ".join(expanded_terms)
    
    def get_all_terms_by_context(self, context: TermContext) -> Dict[str, str]:
        """
        Get all colloquial terms for a specific context.
        
        Args:
            context: Term context to filter by
            
        Returns:
            Dictionary of colloquial_term -> formal_terms
        """
        result = {}
        
        for term_dict in [
            self.disease_terms,
            self.pest_terms,
            self.scheme_terms,
            self.regional_terms,
            self.treatment_terms,
            self.symptom_terms
        ]:
            for term, (formal, term_context) in term_dict.items():
                if term_context == context:
                    result[term] = formal
        
        return result
    
    def get_all_mappings(self) -> Dict[str, Tuple[str, str]]:
        """
        Get all colloquial term mappings.
        
        Returns:
            Dictionary of colloquial_term -> (formal_terms, context)
        """
        result = {}
        
        for term_dict in [
            self.disease_terms,
            self.pest_terms,
            self.scheme_terms,
            self.regional_terms,
            self.treatment_terms,
            self.symptom_terms
        ]:
            for term, (formal, context) in term_dict.items():
                result[term] = (formal, context.value)
        
        return result
    
    def is_colloquial_term(self, term: str) -> bool:
        """
        Check if a term is a known colloquial term.
        
        Args:
            term: Term to check
            
        Returns:
            True if term is in colloquial dictionary
        """
        return self.map_term(term) is not None
    
    def get_context(self, term: str) -> Optional[TermContext]:
        """
        Get the context category for a colloquial term.
        
        Args:
            term: Colloquial term
            
        Returns:
            TermContext or None if not found
        """
        mapping = self.map_term(term)
        if mapping:
            return mapping[1]
        return None
