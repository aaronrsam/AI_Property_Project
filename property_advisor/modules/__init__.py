from .schemas import (
    State,
    PropertyType,
    PriceSegment,
    RentSegment,
    SchemeType,
    Property,
    Rental,
    IncomeRecord,
    SuburbNode,
    RentalNode,
    IncomeRegionNode,
    PropertyTypeNode,
    MacroIndicator,
    GovernmentScheme,
    StampDutyRule,
    UserProfile,
    EligibilityResult,
    SuburbRecommendation,
    PricePrediction,
    RiskAssessment,
    AdvisorResponse,
    RankingCriteria,
    get_government_schemes,
    get_stamp_duty_rules,
)

from .knowledge_graph import PropertyKnowledgeGraph

try:
    from .price_predictor import (
        train_all_models,
        predict_price,
        load_property_data,
    )
except ImportError:
    pass

try:
    from .llm_advisor import (
        get_advice,
        chat_response,
        build_results_context,
    )
except ImportError:
    pass

__all__ = [
    "State",
    "PropertyType",
    "PriceSegment",
    "RentSegment",
    "SchemeType",
    "Property",
    "Rental",
    "IncomeRecord",
    "SuburbNode",
    "RentalNode",
    "IncomeRegionNode",
    "PropertyTypeNode",
    "MacroIndicator",
    "GovernmentScheme",
    "StampDutyRule",
    "UserProfile",
    "EligibilityResult",
    "SuburbRecommendation",
    "PricePrediction",
    "RiskAssessment",
    "AdvisorResponse",
    "RankingCriteria",
    "PropertyKnowledgeGraph",
    "get_government_schemes",
    "get_stamp_duty_rules",
]
