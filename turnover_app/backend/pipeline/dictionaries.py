# Cleaning dictionaries copied from main.ipynb (cells 18, 29, 31 and 33).
# Only what Likes, Dislikes, Title and Place need is kept.
# Do not edit these by hand. They must match the notebook used for training.
import re

# Company words to remove
COMPANY_STOPWORDS = ["capgemini", "tata", "motors", "motor", "mahindra", "maruti", "pvt", "lg", "ltd", "india", "havell", "suzuki", "aricent"]
# Text values that really mean missing
PSEUDO_MISSING = [
    "na", "n/a", "n.a.", "n/a.", "none", "null", "nan", "nil",
    "-", "--", "---", "?", "??", ".", "..", "...",
    "unknown", "not applicable", "not available", "not provided",
    "not specified", "not disclosed", "no data", "no info",
    "test", "tbd", "todo", "undefined", "null value",
    ""
]
# Random seed used in the notebook
RANDOM_STATE = 42

# Matches a Dislikes comment that only says nothing / none / n/a
NONE_RE = (r"^[\W_]*(nothing|no|none|nil|nill|na|n/?a|n a|nope|nahi|kuch nahi|kuch nhi)"
           r"(?: (?:as such|as of now|else|much|special|specific|like that|to mention|to say|to dislike|"
           r"at all|dislike|for dislike|any|any dislike|dislikes?|comments?|complaints?|issues?|problems?|"
           r"cons|reason|here|particular))?[\W_]*$")

# Short forms in job titles -> full word
TITLE_ABBR = {
    "sr": "senior", "snr": "senior", "jr": "junior", "jnr": "junior",
    "asst": "assistant", "assit": "assistant", "dy": "deputy", "dep": "deputy",
    "mgr": "manager", "mngr": "manager", "exec": "executive", "hr": "human resource",
    "sw": "software", "mgmt": "management", "it": "information technology",
    "fse": "field service engineer",
    "gm": "general manager", "agm": "assistant general manager",
    "dgm": "deputy general manager", "vp": "vice president",
    "avp": "assistant vice president", "svp": "senior vice president",
    "get": "graduate engineer trainee", "det": "diploma engineer trainee",
    "mt": "management trainee", "tl": "team leader",
    "sde": "software development engineer", "asm": "area sales manager",
    "tse": "territory sales executive", "rsm": "regional sales manager",
    "zsm": "zonal sales manager", "nsm": "national sales manager",
    "consultent": "consultant", "acounts": "accounts", "acountant": "accountant",
}
# Words that depend on position: at the end of the title / in the middle
TITLE_ABBR_END = {"admin": "administrator", "eng": "engineer", "engr": "engineer", "dev": "developer"}
TITLE_ABBR_MID = {"admin": "administration", "eng": "engineering", "engr": "engineering", "dev": "development"}

# Words that mark a level or a role (used to find the main role in a title)
LEVEL_WORDS = (r"intern|trainee|apprentice|junior|associate|assistant|deputy|senior|lead|"
                r"manager|head|director|executive|officer|engineer|analyst|consultant|"
                r"developer|architect|specialist|supervisor|technician|accountant|"
                r"administrator|coordinator|partner|president|incharge|operator|recruiter")

# A title ends with one of these words when it is a complete role name
ROLE_END_RE = re.compile(r"(" + LEVEL_WORDS + r"|workman|foreman|keeper|assistant|trainer|promoter|scientist|master)$")
LEVEL_RE = re.compile(LEVEL_WORDS)

# Place names that appear in the Title column by mistake
PLACE_WORDS = {"pune", "mumbai", "delhi", "gurugram", "gurgaon", "bangalore", "bengaluru",
                "chennai", "hyderabad", "noida", "kolkata", "ahmedabad", "midc",
                "ranjangaon", "india", "chakan"}

# Company names and sentence fragments that appear in the Title column by mistake
COMPANY_RE = re.compile(r"private limited|pvt|ltd|limited|\binc\b|corporation|capgemini|"
                        r"having|years of|currently|looking for|at lg|bu of")

# Text fixes applied before the abbreviations (regex, replacement)
TITLE_PRE_REPLACE = [
    (r"\bin\s*-?\s*charge\b", "incharge"),
    (r"\be\s*-\s*commerce\b", "ecommerce"),
    (r"\bco\s*-\s*coordinator\b", "coordinator"),
    (r"\bco\s*-\s*ordinator\b", "coordinator"),
    (r"\bco\s+coordinator\b", "coordinator"),
    (r"\bback\s*-?\s*office\b", "backoffice"),
    (r"\bhuman\s+resources\b", "human resource")
]

# Standard city name -> other names for it (spelling errors, old names, local areas)
PLACE_GROUPS = {
    "bangalore": [
        "bengaluru", "banglore", "bengalore", "bangaluru", "banaglore", "bangalorr", "bangalor",
        "bagalore", "bamgalore", "banagalore", "bngalore", "bbangalore", "banngalore", "bangakore",
        "blr", "blore", "bangalore rural", "bangalore urban", "bangalore city", "bengaluru rural",
        "whitefield", "white field", "epip", "epip zone", "dtp", "itpl", "bmp", "psn", "ecospace",
        "eco space", "electronic city", "marathalli", "bellandur", "garudacharpalya",
        "divyashree tech park", "divya shree tech park", "divyasree", "divyashree",
        "manyata tech park", "kengeri", "kadubeesanahalli", "brigade metropolis",
        "prestige tech park", "anekal", "igate", "vydehi",
    ],
    "mumbai": [
        "bombay", "mumbi", "mumbia", "mubai", "munbai", "mumabai", "mumbay", "navi mumbai",
        "new mumbai", "nai mumbai", "mumbai suburban", "airoli", "aroli", "aeroli", "vikhroli",
        "vikroli", "kandivali", "kandivli", "kandiwali", "andheri", "goregaon", "worli", "sion",
        "thane mumbai", "chinchpokli", "parel", "lower parel", "malad", "kurla", "vashi", "nerul",
        "mahim", "dadar", "fort", "cst", "sakinaka", "saki naka", "jogeshwari", "kanjur marg",
        "kharghar", "ckp", "mira road", "mira bhayandar", "powai", "belapur", "ghatkopar",
    ],
    "pune": [
        "puna", "pube", "pume", "punr", "pu ne", "pu e", "pune city", "pimpri", "pimpari",
        "pimpri chinchwad", "pimpari chinchwad", "pcmc", "chinchwad", "chichwad", "chakan",
        "ranjangaon", "ranjangoan", "ranjangon", "ranjangao", "ranjangav", "rajangaon", "talwade",
        "talawade", "talwde", "talvade", "hinjewadi", "hinjawadi", "hinnewadi", "kharadi",
        "hadapsar", "chikhali", "chikali", "chikhli", "shirur", "baner", "viman nagar",
        "kalyani nagar", "kalyaninagar", "magarpatta", "nigdi", "bhosari", "alandi", "maval",
        "kasarwadi", "shirwal", "kothrud", "wakad", "pashan", "bhugaon",
    ],
    "chennai": [
        "channai", "chenai", "chennnai", "chrnnai", "chennao", "chennau", "chnnai", "madras",
        "karapakkam", "karapakam", "karappakkam", "kottivakkam", "siruseri", "siru seri",
        "mahindra world city", "mahindra city", "mahendra city", "mrv", "mipl", "omr", "mwc",
        "pct", "sipcot", "sholinganallur", "perungudi", "guindy", "ambattur", "sunguvarchatram",
        "redhills", "kattupakkam",
    ],
    "hyderabad": [
        "hyd", "hydrabad", "hyderbad", "hydrabaad", "hyderabd", "heydrabad", "hyderadad",
        "hydarabaad", "hyderabaf", "hayderbad", "secunderabad", "secundrabad", "gachibowli",
        "nanakramguda", "nankramguda", "begumpet", "kukatpally", "kokapet", "gar campus", "gar",
        "hitech city", "hi tech city", "madhapur", "panjagutta", "himayathnagar", "balanagar",
        "financial district",
    ],
    "kolkata": [
        "calcutta", "kolkatta", "kolkota", "kolkat", "kolka", "kolkatq", "new town", "newtown",
        "salt lake", "saltlake", "candor", "rajarhat", "behala", "howrah", "barasat",
    ],
    "delhi": [
        "new delhi", "delhi ncr", "dehli", "dheli", "dilhi", "delhu", "south delhi", "west delhi",
        "okhla", "saket", "vasant kunj", "sarita vihar", "rajouri garden", "alipur", "moti nagar",
        "delhi cantt", "tss delhi", "ncr", "dli", "nehru place", "connaught place",
    ],
    "noida": [
        "nodia", "niida", "noda", "noi", "nsez", "noida phase", "noida sez", "greater noida west",
        "noida up",
    ],
    "greater noida": [
        "gr noida", "greator noida", "grater noida", "greter noida", "great noida", "g noida",
        "gautam buddha nagar", "gautam budh nagar",
    ],
    "gurgaon": [
        "gurugram", "gurgoan", "gurgaun", "gurgaum", "gurgram", "grugram", "gudgaon", "gugaon",
        "gurugaon", "gurugam", "guragaon", "gurgav", "gurgao", "gurg", "ggn", "gurgon", "gurgoun",
        "gungaon", "gurugon", "gurugarm", "gurugrm", "gurugaram", "gurgaom", "manesar", "maneser",
        "maneshar", "manaser", "manessar", "manisar", "mansear", "maneswar", "manswar",
        "manesher", "maneasar", "manser", "imt manesar", "imt maneshar", "imt manser",
        "cyber city", "dlf", "sec gurgaon",
    ],
    "ahmedabad": [
        "ahemdabad", "ahmadabad", "ahemadabad", "ahemedabad", "ahmdabad", "ahemadaba", "mahemdabad",
    ],
    "lucknow": ["lko", "locknow", "lacknow", "lukhnow", "luck", "gomti nagar lucknow"],
    "kochi": ["cochin", "kochin", "ernakulam", "kakkanad", "infopark"],
    "trichy": [
        "tiruchirappalli", "tiruchirapalli", "trichirappalli", "trichirapalli", "tiruchirapali",
        "thirutchirapalli", "thiruchirapalli",
    ],
    "pondicherry": ["puducherry", "pondychery"],
    "nashik": ["nasik", "satpur nashik"],
    "visakhapatnam": ["vizag", "vishakapatnam", "visakhapatanam", "vizag city", "vishakhapatnam"],
    "vadodara": ["baroda", "vadodra", "waghodia"],
    "mysore": ["mysuru"],
    "mangalore": ["mangaluru", "manglore"],
    "thiruvananthapuram": ["trivandrum"],
    "kozhikode": ["calicut"],
    "prayagraj": ["allahabad"],
    "hubli": ["hubballi", "hubli dharwad", "hubballi dharwad", "hubli-dharwad"],
    "shivamogga": ["shimoga", "shivmogga"],
    "belagavi": ["belgaum"],
    "jamshedpur": [
        "tatanagar", "tata nagar", "telco", "jsr", "kadma", "jamsedpur", "jamshepur", "jamshadpur",
        "jamshedpir", "tata motors jamshedpur", "tata jamshedpur",
    ],
    "kanpur": ["kanpur nagar", "kanpur dehat"],
    "bhubaneswar": ["bbsr", "bhubneswar", "bhubaneshwar", "bhubneshwar"],
    "ghaziabad": ["gzb", "gaziabad", "ghazibad", "sahibabad", "sahibaabad"],
    "gorakhpur": ["gkp"],
    "varanasi": ["vns", "varansi", "banaras", "benares"],
    "chandigarh": ["chd", "chandighar"],
    "rudrapur": ["rudarpur", "rudrpur", "kichha"],
    "pantnagar": [
        "pant nagar", "pantnager", "panthnagar", "pantanagar", "pantnagr", "panagar", "tml pantnagar",
    ],
    "neemrana": ["nimrana", "nemrana", "neemarana", "neemran", "neeeemrana", "ghiloth"],
    "sanand": ["sanad", "sanand gidc"],
    "zaheerabad": ["zahirabad", "zaheerbad"],
    "silvassa": ["dadra", "dadra and nagar haveli", "dadra nagar haveli", "dadra nagar haweli"],
    "kota": ["kotah"],
    "hardwar": ["haridwar", "hridwar"],
    "dharwad": ["dharawad", "dharwada", "tata motors dharwad"],
    "jhajjar": ["jhajhar"],
    "vijayawada": ["vijaywada"],
    "coimbatore": ["covai"],
    "thanjavur": ["tanjore"],
    "tirupati": ["tirupathi"],
    "rajahmundry": ["rajamundry", "rajhmundry"],
    "kanchipuram": ["kancheepuram"],
    "chengalpattu": ["chengalpet", "chengelpattu"]
}

# Standard state name -> common spelling errors
STATE_GROUPS = {
    "haryana": ["hariyana", "harayana"],
    "uttarakhand": ["uttrakhand", "utrakhand", "uttarkhand", "uttra khand"],
    "rajasthan": ["rajsthan", "rajastan", "rajshtan"],
    "gujarat": ["gujrat", "gujraat"],
    "maharashtra": ["maharastra"],
    "kerala": ["kerla"],
    "uttar pradesh": ["uttar pardesh"],
    "odisha": ["orissa"],
    "tamil nadu": ["tamilnadu"],
    "himachal pradesh": ["himachal"],
    "jharkhand": ["jaharkhand"],
}

# Lookup: every variant -> standard name
PLACE_ALIAS = {}
for _std, _variants in PLACE_GROUPS.items():
    PLACE_ALIAS[_std] = _std
    for _v in _variants:
        PLACE_ALIAS[_v] = _std
for _std, _variants in STATE_GROUPS.items():
    for _v in _variants:
        PLACE_ALIAS[_v] = _std

# Single-word cities: if one appears in a place name, the place is that city
PLACE_CITY_WORDS = {k for k in PLACE_GROUPS if " " not in k} | {
    "bengaluru", "gurugram", "manesar", "whitefield", "airoli", "chakan", "pimpri", "chinchwad",
}
PLACE_MULTI_WORD_CITIES = sorted([k for k in PLACE_GROUPS if " " in k], key=len, reverse=True)

# States with common spelling errors (a state is not a city)
PLACE_STATES = {
    "maharashtra", "maharastra", "karnataka", "karnatak", "tamil nadu", "tamilnadu", "telangana",
    "andhra pradesh", "kerala", "kerla", "gujarat", "gujrat", "gujraat", "rajasthan", "rajsthan",
    "rajastan", "rajshtan", "haryana", "hariyana", "harayana", "uttar pradesh", "uttar pardesh",
    "up", "uttarakhand", "uttrakhand", "utrakhand", "uttarkhand", "uttra khand", "uk",
    "himachal pradesh", "himachal", "punjab", "bihar", "jharkhand", "jaharkhand", "odisha",
    "orissa", "west bengal", "madhya pradesh", "mp", "chhattisgarh", "assam", "goa",
    "jammu and kashmir", "jammu kashmir", "tripura", "manipur", "meghalaya", "nagaland",
    "andaman and nicobar islands", "daman and diu", "puducherry", "chandigarh", "india",
}

# Values that are not a place at all
PLACE_NOT_A_PLACE = {
    "yes", "no", "any", "hr", "office", "head office", "company", "xyz", "capgemini", "team member",
    "quality", "site", "site office", "project site", "home", "wfh", "remote", "work from home",
    "anywhere", "any where", "any location", "any city", "any place", "nothing", "nill", "nil",
    "ok", "hell", "pine", "logo", "sdf", "anonymous", "confidential", "somewhere", "store", "plant",
    "factory", "pan india", "all india", "north india", "south india", "north east", "south",
    "multiple locations", "phase", "client location", "working in client location", "mis analyst",
    "writing", "doesn t matter", "no idea", "place", "company location", "igate office",
    "capgemini campus", "capgemini bmp", "world truck", "tata", "tata motors", "maruti",
    "maruti suzuki", "mummy", "it s on the process", "in", "na", "nan", "none", "null", "unknown",
    "not applicable", "india",
}
PLACE_NOT_A_PLACE_RE = re.compile(
    r"\bany\b|anywhere|client|remote|wfh|work from home|pan india|all india|multiple|no idea|"
    r"nothing|don t know|doesn t|internship|experience|capgemini|private limited|pvt|ltd|"
    r"campus|office|plant|factory")
