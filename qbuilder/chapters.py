"""Syllabus chapters and keyword-based chapter tagging."""
import re

OLD_SYLLABUS = "(old syllabus)"

# chapter -> (subject, keyword pattern)
CHAPTERS = {
    "Chemical Reactions and Equations": ("chemistry", r"decomposition|displacement|redox|oxidi[sz]|balanced|combination reaction|precipit|exothermic|endothermic|corrosion|rancid|chemical equation|chemical change|silver chloride|lead nitrate|magnesium ribbon|reducing agent|undergoes reduction|copper sulphate|CuSO4|burnt in|chemical reaction does not|granulated zinc"),
    "Acids, Bases and Salts": ("chemistry", r"(?<!lactic )(?<!amino )(?<!fatty )(?<!hydrochloric )(?<!sulphuric )(?<!nitric )(?<!ethanoic )(?<!dilute )\bacids?\b|\bbases?\b|\bpH\b|\bsalts\b|gypsum|name of the salt|salt present|tooth enamel|potassium nitrate|sodium bicarbonate|egg-?shells|hydrogen chloride gas|litmus|baking soda|washing soda|plaster of paris|bleaching|brine|water of crystalli|neutrali[sz]|indicator|common salt|gypsum|chlor-?alkali|antacid"),
    "Metals and Non-metals": ("chemistry", r"\bmetals?\b|non-?metal|reactivity series|\bores?\b|alloy|amphoteric|thermit|ionic compound|electrolytic refining|roasting|calcination|anode mud|rust|galvani[sz]|aqua regia|cinnabar|(loses?|gains?) electrons|electron[- ]dot structures? of.*(sodium|magnesium)|anion|physical propert|carbon reduces"),
    "Carbon and its Compounds": ("chemistry", r"carbon compound|hydrocarbon|ethanol|ethanoic|\besters?\b|esterification|\bsoaps?\b|micelle|covalent|isomer|homologous|functional group|alkane|alkene|alkyne|hydrogenation|methane|ethene|butane|propan|benzene|saponification|detergent|catenation|\bcarbon has\b|carbon atoms?|vegetable oils?|\boils\b|homologue|ethyl ethanoate"),
    "Life Processes": ("biology", r"photosynthe|stomata|respirat|breath|exchange of gases|nasal|cartilage|\broots?\b|digest|\bheart\b|\bblood\b(?! sugar)|xylem|phloem|nephron|kidney|excret|transpiration|alveol|enzyme|\bbile\b|saliva|lymph|nutrition|autotroph|glucose|pyruvate|intestine|haemoglobin|villi|anaerobic|veins?\b|vascular|urine|synthesi[sz]e? (?:of )?proteins|amoeba takes|breaks down the food|topmost leaves|oxygen free|translocation|artery|arteries"),
    "Control and Coordination": ("biology", r"neuron|\bnerve|nervous|reflex|\bbrain\b|hormone|auxin|synap|tropism|insulin|adrenal|thyrox|endocrine|spinal cord|tendril|cerebell|gibberellin|cytokinin|abscisic|touch-me-not|chhui-mui|stimul|olfactory|gustatory|receptor|electrical impulse|chemical communication|fighting or running|in response to|directional|cheetah"),
    "How do Organisms Reproduce?": ("biology", r"reproduc|pollinat|\bflowers?\b.*(stamen|pistil|sexual)|fertili[sz]ation|contracept|uterus|\bovary|ovule|budding|fission|regenerat|placenta|menstru|testis|testes|vegetative propagation|spore|fallopian|puberty|foeticide|zygote|stamen|pistil|rhizopus|spirogyra|unsafe sex|sexually transmitted|variations?\b.*(species|survival)|survival of a species|\bseed\b|bisexual|unisexual|germ cells|rose and banana"),
    "Heredity": ("biology", r"heredit|mendel|\btraits?\b|\bgenes?\b|dominant|recessive|\bF ?[12]\b|progeny|crossed|cross between|garden pea|sex of (?:a |the )?(?:new-?born|child|offspring)|responsible for the sex|human child|sex[- ]determination|sex chromosome|chromosome|genotype|phenotyp|inherit|dihybrid|monohybrid"),
    "Light - Reflection and Refraction": ("physics", r"mirror|\blens(es)?\b|refract|reflect|focal length|magnification|ray diagram|snell|optical cent|principal (axis|focus)|dioptre|glass slab"),
    "The Human Eye and the Colourful World": ("physics", r"human eye|eye lens|myopi|hypermetropi|presbyopi|prism|dispersion|scatter|rainbow|twinkl|accommodation|ciliary|retina|cornea|tyndall|spectrum|defect of vision|\biris\b|pupil|blue colour|colour of the sky|danger signals?|reddish|far-sighted|path of a beam|near point|far point|atmospheric refraction"),
    "Electricity": ("physics", r"resist|\bohm|potential difference|ammeter|voltmeter|electric(al)? (current|power|circuit|energy|bulb|heater|iron)|\bkWh\b|joule|heating effect|in series|in parallel|\bvolts?\b|\bwatts?\b|filament|coulomb|electric source|Q, I and t"),
    "Magnetic Effects of Electric Current": ("physics", r"magnet|solenoid|fleming|compass|electric fuse|\bfuse\b|earth wire|live wire|short[- ]circuit|overload|thumb rule|domestic circuit|neutral wire"),
    "Our Environment": ("biology", r"food (chain|web)|trophic|ozone|ecosystem|biodegradable|decomposer|biomagnif|biological magnif|\bCFC|garbage|waste|environment|ozone|5 ?R's|levels of atmosphere|upper (layers? of|atmosphere)|aquarium|consumers?\b|producers?\b|pesticide"),
    # Topics no longer in the current syllabus, kept so they can be filtered out.
    "Periodic Classification (old syllabus)": ("chemistry", r"periodic table|electro ?positive|noble gas|metalloid|atomic mass|group number|same group|atomic number|mendeleev|dobereiner|newlands|triads?\b|atomic (radius|size)|periodic classification|modern periodic"),
    "Evolution (old syllabus)": ("biology", r"evolution|fossil|homologous organ|analogous organ|speciation|natural selection"),
    "Energy Sources and Resources (old syllabus)": ("physics", r"biogas|hydro ?power|solar (cell|cooker)|nuclear energy|fossil fuel|wind energy|\bdams?\b|water harvesting|chipko|sustainable|conservation of forest|stakeholder|water intensive|sources? of energy"),
}

# Phrases that settle the chapter whatever other keywords appear. First match wins.
DECISIVE = [
    (r"homologous structures", "Evolution (old syllabus)"),
    (r"local tribals", "Energy Sources and Resources (old syllabus)"),
    (r"maintenance functions|anaerobic process", "Life Processes"),
    (r"\bmendel(?!eev)|pea plants? (?:is|are|was|were) crossed|proteins control the expression|determines the sex", "Heredity"),
    (r"role of cytokinin|involuntary action", "Control and Coordination"),
    (r"future root", "How do Organisms Reproduce?"),
    (r"bifocal|eye defect|defects? of (?:the eye|vision)|eyeball has elongated", "The Human Eye and the Colourful World"),
    (r"resistance of a metal wire", "Electricity"),
    (r"organic compounds :|acetic acid prepared", "Carbon and its Compounds"),
    (r"reactivity series of elements|sulphide ore|amphoteric oxide", "Metals and Non-metals"),
    (r"prepared from gypsum|family of salts|molecules of water of crystalli|soap and glass industries"
     r"|bulb will glow", "Acids, Bases and Salts"),
]


def chapter_of(text):
    """Return (chapter, subject), or (None, None) if nothing matches."""
    def score(pattern):  # distinct keywords first, total mentions as tie-break
        hits = [m.group(0).lower() for m in re.finditer(pattern, text, re.I)]
        return len(set(hits)), len(hits)

    chapter = next((name for pattern, name in DECISIVE if re.search(pattern, text, re.I)), None)
    if chapter is None:
        scores = {name: score(pattern) for name, (_, pattern) in CHAPTERS.items()}
        chapter = max(scores, key=scores.get)
        if scores[chapter] == (0, 0):
            return None, None
    return chapter, CHAPTERS[chapter][0]


def in_current_syllabus(chapter):
    return chapter is not None and not chapter.endswith(OLD_SYLLABUS)
