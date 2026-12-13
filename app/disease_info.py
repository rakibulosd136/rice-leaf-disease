"""[Person A] Rog er tothyo (app e dekhano hoy).

CAUTION: `symptoms` ar `management` ei file e ekhono KHALI. Krishok er khetre vul poramorsho
khotikor, tai eigulo nijera BRRI (Bangladesh Rice Research Institute) ba DAE (Department of
Agricultural Extension) er official source theke dekhe likhbe, ar source ta `source` e dio.
`pathogen` ar `type` dataset er page theke neya.
"""
import re

FALLBACK_ADVICE = (
    "Detailed advice has not been added yet. Please show the leaf to your local "
    "Upazila Agriculture Officer (DAE) or contact BRRI for treatment advice."
)

DISEASE_INFO = {
    "healthy": {
        "display_name": "Healthy Rice Leaf", "bangla_name": "", "type": "None",
        "pathogen": "", "is_healthy": True,
        "symptoms": "", "management": "", "source": "",
    },
    "bacterial_leaf_blight": {
        "display_name": "Bacterial Leaf Blight", "bangla_name": "", "type": "Bacterial",
        "pathogen": "Xanthomonas oryzae pv. oryzae", "is_healthy": False,
        "symptoms": "", "management": "", "source": "",  # TODO (Person A): BRRI/DAE theke
    },
    "brown_spot": {
        "display_name": "Brown Spot", "bangla_name": "", "type": "Fungal",
        "pathogen": "Cochliobolus miyabeanus", "is_healthy": False,
        "symptoms": "", "management": "", "source": "",  # TODO
    },
    "leaf_scald": {
        "display_name": "Leaf Scald", "bangla_name": "", "type": "Fungal",
        "pathogen": "Microdochium oryzae", "is_healthy": False,
        "symptoms": "", "management": "", "source": "",  # TODO
    },
    "narrow_brown_leaf_spot": {
        "display_name": "Narrow Brown Leaf Spot", "bangla_name": "", "type": "Fungal",
        "pathogen": "Cercospora janseana", "is_healthy": False,
        "symptoms": "", "management": "", "source": "",  # TODO
    },
    "rice_hispa": {
        "display_name": "Rice Hispa", "bangla_name": "", "type": "Insect pest (not a disease)",
        "pathogen": "Dicladispa armigera", "is_healthy": False,
        "symptoms": "", "management": "", "source": "",  # TODO
    },
    "sheath_blight": {
        "display_name": "Sheath Blight", "bangla_name": "", "type": "Fungal",
        "pathogen": "Rhizoctonia solani", "is_healthy": False,
        "symptoms": "", "management": "", "source": "",  # TODO
    },
    "leaf_blast": {
        "display_name": "Leaf Blast", "bangla_name": "", "type": "Fungal",
        "pathogen": "Pyricularia oryzae", "is_healthy": False,
        "symptoms": "", "management": "", "source": "",  # TODO
    },
}

# Folder er naam (normalize kora) e ei keyword thakle oi key. Order important:
# "sheath blight" ke age check korte hobe, na hole "blight" diye bhul match hobe.
_KEYWORDS = [
    ("healthy", "healthy"),
    ("narrow", "narrow_brown_leaf_spot"),
    ("sheath", "sheath_blight"),
    ("bacterial", "bacterial_leaf_blight"),
    ("blb", "bacterial_leaf_blight"),
    ("brownspot", "brown_spot"),
    ("scald", "leaf_scald"),
    ("hispa", "rice_hispa"),
    ("blast", "leaf_blast"),
]


def _normalize(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


def get_info(class_name):
    """Dataset er class folder naam diye info dey. Match na hole None dey."""
    norm = _normalize(class_name)
    for keyword, key in _KEYWORDS:
        if keyword in norm:
            info = dict(DISEASE_INFO[key])
            info["symptoms"] = info["symptoms"] or ""
            info["management"] = info["management"] or FALLBACK_ADVICE
            return info
    return None
