"""
Seasonal Alerts Module for Agriculture Chatbot RAG System

This module provides seasonal disease alerts and preventive recommendations
based on weather patterns, seasons, and location to help farmers take
timely preventive action.

Task: 27.3 - Implement Seasonal Alerts
Enhancement: Timely preventive advice
"""

import logging
from typing import List, Dict, Any, Optional
from datetime import datetime
from enum import Enum

logger = logging.getLogger(__name__)


class Season(Enum):
    """Seasons in India for agricultural context."""
    WINTER = "winter"  # December - February
    SUMMER = "summer"  # March - May
    MONSOON = "monsoon"  # June - September
    POST_MONSOON = "post_monsoon"  # October - November


class Region(Enum):
    """Major citrus-growing regions in India."""
    NORTH = "north"  # Punjab, Himachal Pradesh
    SOUTH = "south"  # Tamil Nadu, Karnataka, Andhra Pradesh
    WEST = "west"  # Maharashtra, Gujarat
    EAST = "east"  # Assam, West Bengal
    CENTRAL = "central"  # Madhya Pradesh
    GENERAL = "general"  # Default for all regions


class SeasonalAlerts:
    """
    Seasonal Alerts system for providing timely agricultural advice.
    
    Features:
    - Define seasonal disease patterns (monsoon → fungal diseases)
    - Location-based seasonal recommendations
    - Current season detection
    - Relevant alerts based on query context
    - Preventive advice for upcoming seasonal issues
    
    Alert Types:
    - Disease alerts (seasonal disease risks)
    - Pest alerts (seasonal pest activity)
    - Management alerts (preventive measures)
    - Weather alerts (weather-related risks)
    """
    
    def __init__(self, enabled: bool = True):
        """
        Initialize Seasonal Alerts system.
        
        Args:
            enabled: Whether seasonal alerts are enabled
        """
        self.enabled = enabled
        
        # Build seasonal disease patterns
        self._seasonal_patterns = self._build_seasonal_patterns()
        
        # Build location-specific patterns
        self._location_patterns = self._build_location_patterns()
        
        logger.info(
            f"Seasonal alerts initialized "
            f"(enabled: {'yes' if enabled else 'no'}, "
            f"patterns: {len(self._seasonal_patterns)})"
        )
    
    def _build_seasonal_patterns(self) -> Dict[Season, List[Dict[str, Any]]]:
        """
        Build seasonal disease and pest patterns.
        
        Returns:
            Dictionary mapping seasons to alert patterns
        """
        return {
            Season.MONSOON: [
                {
                    'type': 'disease',
                    'name': 'Fungal Diseases',
                    'diseases': ['melanose', 'scab', 'anthracnose', 'brown rot', 'gummosis'],
                    'severity': 'high',
                    'description': 'High humidity and rainfall during monsoon create ideal conditions for fungal diseases.',
                    'preventive_measures': [
                        'Apply copper-based fungicides before monsoon onset',
                        'Ensure proper drainage in orchards',
                        'Prune trees to improve air circulation',
                        'Remove infected plant debris',
                        'Apply Bordeaux mixture as preventive spray'
                    ],
                    'timing': 'Apply preventive sprays 2-3 weeks before expected monsoon'
                },
                {
                    'type': 'disease',
                    'name': 'Citrus Canker',
                    'diseases': ['canker', 'bacterial canker'],
                    'severity': 'high',
                    'description': 'Wind-driven rain during monsoon spreads citrus canker bacteria rapidly.',
                    'preventive_measures': [
                        'Apply copper sprays before and after heavy rains',
                        'Avoid overhead irrigation',
                        'Remove and destroy infected plant parts',
                        'Use windbreaks to reduce wind-driven rain',
                        'Maintain proper plant spacing'
                    ],
                    'timing': 'Critical period: June-September'
                },
                {
                    'type': 'pest',
                    'name': 'Citrus Leafminer',
                    'pests': ['leafminer', 'citrus leafminer'],
                    'severity': 'medium',
                    'description': 'Leafminer activity increases during monsoon flush growth.',
                    'preventive_measures': [
                        'Monitor new flush growth regularly',
                        'Apply neem-based pesticides',
                        'Use pheromone traps for monitoring',
                        'Avoid excessive nitrogen fertilization'
                    ],
                    'timing': 'Monitor during flush periods'
                }
            ],
            Season.POST_MONSOON: [
                {
                    'type': 'disease',
                    'name': 'Citrus Greening (HLB)',
                    'diseases': ['greening', 'hlb', 'huanglongbing'],
                    'severity': 'critical',
                    'description': 'Asian citrus psyllid population peaks in post-monsoon, spreading HLB.',
                    'preventive_measures': [
                        'Intensive psyllid monitoring and control',
                        'Apply systemic insecticides',
                        'Remove symptomatic trees immediately',
                        'Use certified disease-free planting material',
                        'Maintain vector-free nurseries'
                    ],
                    'timing': 'Critical control period: October-November'
                },
                {
                    'type': 'pest',
                    'name': 'Asian Citrus Psyllid',
                    'pests': ['psyllid', 'asian citrus psyllid'],
                    'severity': 'critical',
                    'description': 'Psyllid populations surge after monsoon, increasing HLB transmission risk.',
                    'preventive_measures': [
                        'Weekly monitoring of psyllid populations',
                        'Apply imidacloprid or thiamethoxam',
                        'Use yellow sticky traps',
                        'Control flush growth timing',
                        'Biological control with parasitoids'
                    ],
                    'timing': 'Peak activity: October-December'
                },
                {
                    'type': 'disease',
                    'name': 'Sooty Mold',
                    'diseases': ['sooty mold', 'black mold'],
                    'severity': 'medium',
                    'description': 'Sooty mold develops on honeydew from aphids and scales after monsoon.',
                    'preventive_measures': [
                        'Control aphids and scale insects',
                        'Spray neem oil or insecticidal soap',
                        'Improve air circulation through pruning',
                        'Wash off mold with water spray'
                    ],
                    'timing': 'Monitor after monsoon'
                }
            ],
            Season.WINTER: [
                {
                    'type': 'pest',
                    'name': 'Citrus Rust Mite',
                    'pests': ['rust mite', 'citrus rust mite'],
                    'severity': 'medium',
                    'description': 'Rust mite activity increases in cool, dry winter conditions.',
                    'preventive_measures': [
                        'Apply sulfur-based miticides',
                        'Monitor fruit surface for bronzing',
                        'Maintain adequate irrigation',
                        'Apply wettable sulfur sprays'
                    ],
                    'timing': 'Monitor from December onwards'
                },
                {
                    'type': 'management',
                    'name': 'Frost Protection',
                    'severity': 'high',
                    'description': 'Young citrus trees are vulnerable to frost damage in winter.',
                    'preventive_measures': [
                        'Cover young trees during frost warnings',
                        'Use wind machines or heaters in severe cases',
                        'Avoid pruning before winter',
                        'Maintain soil moisture',
                        'Apply whitewash to trunks'
                    ],
                    'timing': 'December-January in northern regions'
                },
                {
                    'type': 'management',
                    'name': 'Nutrient Management',
                    'severity': 'low',
                    'description': 'Winter is ideal for soil amendment and nutrient application.',
                    'preventive_measures': [
                        'Apply organic manure and compost',
                        'Conduct soil testing',
                        'Apply micronutrients if deficient',
                        'Prepare for spring flush'
                    ],
                    'timing': 'January-February'
                }
            ],
            Season.SUMMER: [
                {
                    'type': 'pest',
                    'name': 'Citrus Fruit Fly',
                    'pests': ['fruit fly', 'citrus fruit fly'],
                    'severity': 'high',
                    'description': 'Fruit fly activity peaks during summer fruit ripening.',
                    'preventive_measures': [
                        'Use pheromone traps for monitoring',
                        'Apply bait sprays (protein hydrolysate + insecticide)',
                        'Collect and destroy fallen fruits',
                        'Use fruit bags for protection',
                        'Harvest fruits at proper maturity'
                    ],
                    'timing': 'Critical period: March-May'
                },
                {
                    'type': 'management',
                    'name': 'Water Stress Management',
                    'severity': 'high',
                    'description': 'Summer heat and water stress can weaken trees and reduce fruit quality.',
                    'preventive_measures': [
                        'Ensure adequate irrigation',
                        'Apply mulch to conserve moisture',
                        'Avoid water stress during fruit development',
                        'Use drip irrigation for efficiency',
                        'Monitor soil moisture regularly'
                    ],
                    'timing': 'April-June'
                },
                {
                    'type': 'pest',
                    'name': 'Spider Mites',
                    'pests': ['spider mite', 'red spider mite'],
                    'severity': 'medium',
                    'description': 'Hot, dry summer conditions favor spider mite populations.',
                    'preventive_measures': [
                        'Maintain adequate irrigation',
                        'Apply miticides if populations are high',
                        'Use predatory mites for biological control',
                        'Avoid excessive dust on leaves'
                    ],
                    'timing': 'Monitor during hot, dry periods'
                }
            ]
        }
    
    def _build_location_patterns(self) -> Dict[Region, List[Dict[str, Any]]]:
        """
        Build location-specific patterns and recommendations.
        
        Returns:
            Dictionary mapping regions to location-specific alerts
        """
        return {
            Region.NORTH: [
                {
                    'type': 'management',
                    'name': 'Cold Protection',
                    'description': 'Northern regions experience severe winter cold requiring special protection.',
                    'recommendations': [
                        'Plant cold-tolerant citrus varieties',
                        'Provide frost protection for young trees',
                        'Delay pruning until after winter',
                        'Use windbreaks to reduce cold wind damage'
                    ]
                }
            ],
            Region.SOUTH: [
                {
                    'type': 'disease',
                    'name': 'Year-round Disease Pressure',
                    'description': 'Warm, humid conditions in southern regions favor continuous disease pressure.',
                    'recommendations': [
                        'Maintain regular fungicide spray schedule',
                        'Focus on canker and melanose control',
                        'Ensure excellent drainage',
                        'Monitor for HLB throughout the year'
                    ]
                }
            ],
            Region.WEST: [
                {
                    'type': 'management',
                    'name': 'Monsoon Management',
                    'description': 'Western regions receive heavy monsoon rainfall requiring special management.',
                    'recommendations': [
                        'Ensure proper drainage systems',
                        'Apply preventive fungicide sprays',
                        'Avoid waterlogging in orchards',
                        'Monitor for root rot diseases'
                    ]
                }
            ],
            Region.EAST: [
                {
                    'type': 'disease',
                    'name': 'High Humidity Diseases',
                    'description': 'Eastern regions have high humidity favoring fungal diseases.',
                    'recommendations': [
                        'Maintain good air circulation through pruning',
                        'Apply copper-based fungicides regularly',
                        'Monitor for melanose and scab',
                        'Use resistant varieties where possible'
                    ]
                }
            ],
            Region.CENTRAL: [
                {
                    'type': 'management',
                    'name': 'Water Management',
                    'description': 'Central regions face water scarcity requiring efficient irrigation.',
                    'recommendations': [
                        'Install drip irrigation systems',
                        'Apply mulch to conserve moisture',
                        'Use water-efficient practices',
                        'Consider drought-tolerant rootstocks'
                    ]
                }
            ]
        }
    
    def get_current_season(self, month: Optional[int] = None) -> Season:
        """
        Determine current season based on month.
        
        Args:
            month: Month number (1-12), defaults to current month
            
        Returns:
            Current season
        """
        if month is None:
            month = datetime.now().month
        
        if month in [12, 1, 2]:
            return Season.WINTER
        elif month in [3, 4, 5]:
            return Season.SUMMER
        elif month in [6, 7, 8, 9]:
            return Season.MONSOON
        else:  # 10, 11
            return Season.POST_MONSOON
    
    def get_seasonal_alerts(
        self,
        query: str,
        intent: str,
        season: Optional[Season] = None,
        region: Optional[Region] = None
    ) -> List[Dict[str, Any]]:
        """
        Get relevant seasonal alerts based on query and context.
        
        Args:
            query: User query text
            intent: Query intent (disease, scheme, hybrid)
            season: Optional season (defaults to current season)
            region: Optional region (defaults to general)
            
        Returns:
            List of relevant seasonal alerts
        """
        if not self.enabled:
            return []
        
        # Determine season
        if season is None:
            season = self.get_current_season()
        
        # Determine region from query if not provided
        if region is None:
            region = self._detect_region_from_query(query)
        
        alerts = []
        
        # Get seasonal patterns for current season
        seasonal_patterns = self._seasonal_patterns.get(season, [])
        
        # Filter alerts relevant to the query
        for pattern in seasonal_patterns:
            if self._is_alert_relevant(pattern, query, intent):
                alert = {
                    'season': season.value,
                    'type': pattern['type'],
                    'name': pattern['name'],
                    'severity': pattern['severity'],
                    'description': pattern['description'],
                    'preventive_measures': pattern['preventive_measures'],
                    'timing': pattern.get('timing', '')
                }
                alerts.append(alert)
        
        # Add location-specific alerts if region is specified
        if region != Region.GENERAL:
            location_patterns = self._location_patterns.get(region, [])
            for pattern in location_patterns:
                if self._is_alert_relevant(pattern, query, intent):
                    alert = {
                        'season': season.value,
                        'region': region.value,
                        'type': pattern['type'],
                        'name': pattern['name'],
                        'description': pattern['description'],
                        'recommendations': pattern['recommendations']
                    }
                    alerts.append(alert)
        
        # Limit to top 3 most relevant alerts
        return alerts[:3]
    
    def _is_alert_relevant(
        self,
        pattern: Dict[str, Any],
        query: str,
        intent: str
    ) -> bool:
        """
        Check if an alert pattern is relevant to the query.
        
        Args:
            pattern: Alert pattern dictionary
            query: User query text
            intent: Query intent
            
        Returns:
            True if alert is relevant
        """
        query_lower = query.lower()
        
        # Check if query mentions diseases/pests in the pattern
        if 'diseases' in pattern:
            for disease in pattern['diseases']:
                if disease.lower() in query_lower:
                    return True
        
        if 'pests' in pattern:
            for pest in pattern['pests']:
                if pest.lower() in query_lower:
                    return True
        
        # Check if pattern type matches intent
        pattern_type = pattern.get('type', '')
        
        if intent == 'disease' and pattern_type in ['disease', 'pest']:
            return True
        
        if intent == 'scheme' and pattern_type == 'management':
            return True
        
        # For general queries, include high-severity alerts
        if pattern.get('severity') == 'critical':
            return True
        
        return False
    
    def _detect_region_from_query(self, query: str) -> Region:
        """
        Detect region from query text.
        
        Args:
            query: User query text
            
        Returns:
            Detected region or GENERAL
        """
        query_lower = query.lower()
        
        # Check for specific state names first (more specific matches)
        # East region keywords (check first to avoid "west" in "west bengal")
        east_keywords = ['west bengal', 'assam', 'odisha', 'bihar', 'jharkhand']
        if any(keyword in query_lower for keyword in east_keywords):
            return Region.EAST
        
        # North region keywords
        north_keywords = ['punjab', 'himachal', 'haryana', 'delhi', 'uttarakhand']
        if any(keyword in query_lower for keyword in north_keywords):
            return Region.NORTH
        
        # South region keywords
        south_keywords = ['tamil nadu', 'karnataka', 'andhra', 'telangana', 'kerala']
        if any(keyword in query_lower for keyword in south_keywords):
            return Region.SOUTH
        
        # West region keywords
        west_keywords = ['maharashtra', 'gujarat', 'goa']
        if any(keyword in query_lower for keyword in west_keywords):
            return Region.WEST
        
        # Central region keywords
        central_keywords = ['madhya pradesh', 'chhattisgarh']
        if any(keyword in query_lower for keyword in central_keywords):
            return Region.CENTRAL
        
        # Check for general directional keywords last
        if 'north' in query_lower and 'east' not in query_lower:
            return Region.NORTH
        if 'south' in query_lower:
            return Region.SOUTH
        if 'west' in query_lower and 'bengal' not in query_lower:
            return Region.WEST
        if 'east' in query_lower:
            return Region.EAST
        if 'central' in query_lower:
            return Region.CENTRAL
        
        return Region.GENERAL
    
    def format_alerts_for_response(self, alerts: List[Dict[str, Any]]) -> str:
        """
        Format seasonal alerts for inclusion in response.
        
        Args:
            alerts: List of alert dictionaries
            
        Returns:
            Formatted alert text
        """
        if not alerts:
            return ""
        
        formatted = "\n\n🌦️ **SEASONAL ALERTS**\n\n"
        
        for i, alert in enumerate(alerts, 1):
            formatted += f"**{i}. {alert['name']}** ({alert['severity'].upper()} severity)\n"
            formatted += f"{alert['description']}\n\n"
            
            if 'preventive_measures' in alert:
                formatted += "**Preventive Measures:**\n"
                for measure in alert['preventive_measures']:
                    formatted += f"• {measure}\n"
            
            if 'recommendations' in alert:
                formatted += "**Recommendations:**\n"
                for rec in alert['recommendations']:
                    formatted += f"• {rec}\n"
            
            if 'timing' in alert and alert['timing']:
                formatted += f"\n⏰ **Timing:** {alert['timing']}\n"
            
            formatted += "\n"
        
        return formatted
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get statistics about seasonal alerts system.
        
        Returns:
            Dictionary with statistics
        """
        total_patterns = sum(
            len(patterns) for patterns in self._seasonal_patterns.values()
        )
        
        total_location_patterns = sum(
            len(patterns) for patterns in self._location_patterns.values()
        )
        
        return {
            'enabled': self.enabled,
            'total_seasonal_patterns': total_patterns,
            'total_location_patterns': total_location_patterns,
            'seasons': len(self._seasonal_patterns),
            'regions': len(self._location_patterns),
            'current_season': self.get_current_season().value
        }
    
    def is_enabled(self) -> bool:
        """Check if seasonal alerts are enabled."""
        return self.enabled


def create_seasonal_alerts(enabled: bool = True) -> SeasonalAlerts:
    """
    Factory function to create SeasonalAlerts instance.
    
    Args:
        enabled: Whether seasonal alerts are enabled
        
    Returns:
        SeasonalAlerts instance
    """
    return SeasonalAlerts(enabled=enabled)
