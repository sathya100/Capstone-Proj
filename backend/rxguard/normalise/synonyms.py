"""Name bridges between RxNorm (US adopted names) and DDInter, plus an offline brand table.

RxGuard keeps RxNorm ingredient names as its canonical form (drug_flags.yaml, FDA labels and the
UI all use them). DDInter mostly uses US names too, but switches to the international (INN) name
for some drugs — e.g. it stores "acetylsalicylic acid", never "aspirin". Without this bridge a real
DDInter pair silently comes back as "not in database". See tests/test_synonyms.py.
"""
from __future__ import annotations

# US / RxNorm name -> the name DDInter uses. Only entries that differ are listed. The table is
# applied only when the target name is actually present in the loaded store (see store.py), so
# extra entries are harmless.
US_TO_DDINTER: dict[str, str] = {
    "aspirin": "acetylsalicylic acid",
    "albuterol": "salbutamol",
    "levalbuterol": "levosalbutamol",
    "rifampin": "rifampicin",
    "isoproterenol": "isoprenaline",
    "mesalamine": "mesalazine",
    "ethinyl estradiol": "ethinylestradiol",
    "acetaminophen": "paracetamol",
    "epinephrine": "adrenaline",
    "norepinephrine": "noradrenaline",
    "meperidine": "pethidine",
    "glyburide": "glibenclamide",
    "cyclosporine": "ciclosporin",
    "lidocaine": "lignocaine",
    "nitroglycerin": "glyceryl trinitrate",
    "dicyclomine": "dicycloverine",
    "phenobarbital": "phenobarbitone",
    "cephalexin": "cefalexin",
    "cephalothin": "cefalotin",
    "beclomethasone": "beclometasone",
    "ethacrynic acid": "etacrynic acid",
    "hydroxyurea": "hydroxycarbamide",
    "meclizine": "meclozine",
    "methimazole": "thiamazole",
    "penicillin g": "benzylpenicillin",
    "propoxyphene": "dextropropoxyphene",
    "tetracaine": "amethocaine",
    "trihexyphenidyl": "benzhexol",
    "leuprolide": "leuprorelin",
    "dextroamphetamine": "dexamfetamine",
    "amphetamine": "amfetamine",
    "methamphetamine": "metamfetamine",
    "cromolyn": "cromoglicic acid",
    "ergonovine": "ergometrine",
    "glycopyrrolate": "glycopyrronium",
    "niacin": "nicotinic acid",
    "phytonadione": "phytomenadione",
    "scopolamine": "hyoscine",
    "torsemide": "torasemide",
    "chlorpheniramine": "chlorphenamine",
    "clomiphene": "clomifene",
    "acyclovir": "aciclovir",
    "valacyclovir": "valaciclovir",
    "cholestyramine": "colestyramine",
    "clorazepate": "clorazepic acid",
    "thioguanine": "tioguanine",
    "benztropine": "benzatropine",
    "sulfamethoxazole": "sulphamethoxazole",
    "alcohol": "ethanol",
}

# Common US brands -> RxNorm ingredient(s). Used only when RxNav is unreachable (NFR-07); with
# network access RxNav resolves every brand. Combination products list each ingredient (FR-03).
OFFLINE_BRANDS: dict[str, list[str]] = {
    # Common cold/flu, fungal, stomach and supplement brands people check at home
    "lamisil": ["terbinafine"], "tamiflu": ["oseltamivir"], "robitussin": ["dextromethorphan"], "zantac": ["ranitidine"], "imodium": ["loperamide"], "lotrimin": ["clotrimazole"], "xyzal": ["levocetirizine"], "dramamine": ["dimenhydrinate"], "excedrin": ["acetaminophen", "aspirin", "caffeine"], "tums": ["calcium carbonate"], "dayquil": ["acetaminophen", "dextromethorphan", "phenylephrine"], "nyquil": ["acetaminophen", "dextromethorphan", "doxylamine"],
    "tylenol": ["acetaminophen"], "paracetamol": ["acetaminophen"], "panadol": ["acetaminophen"],
    "coumadin": ["warfarin"], "jantoven": ["warfarin"],
    "advil": ["ibuprofen"], "motrin": ["ibuprofen"],
    "aleve": ["naproxen"], "naprosyn": ["naproxen"], "celebrex": ["celecoxib"], "mobic": ["meloxicam"],
    "bayer": ["aspirin"], "ecotrin": ["aspirin"],
    "glucophage": ["metformin"],
    "zestril": ["lisinopril"], "prinivil": ["lisinopril"],
    "neurontin": ["gabapentin"], "lyrica": ["pregabalin"],
    "zocor": ["simvastatin"], "lipitor": ["atorvastatin"], "crestor": ["rosuvastatin"],
    "pravachol": ["pravastatin"],
    "biaxin": ["clarithromycin"], "zithromax": ["azithromycin"], "cipro": ["ciprofloxacin"],
    "levaquin": ["levofloxacin"], "bactrim": ["sulfamethoxazole", "trimethoprim"],
    "augmentin": ["amoxicillin", "clavulanate"], "amoxil": ["amoxicillin"],
    "diflucan": ["fluconazole"], "flagyl": ["metronidazole"],
    "plavix": ["clopidogrel"], "eliquis": ["apixaban"], "xarelto": ["rivaroxaban"],
    "pradaxa": ["dabigatran"],
    "lasix": ["furosemide"], "microzide": ["hydrochlorothiazide"], "aldactone": ["spironolactone"],
    "norvasc": ["amlodipine"], "cozaar": ["losartan"], "diovan": ["valsartan"],
    "lopressor": ["metoprolol"], "toprol": ["metoprolol"], "toprol xl": ["metoprolol"],
    "tenormin": ["atenolol"], "coreg": ["carvedilol"],
    "lanoxin": ["digoxin"], "cordarone": ["amiodarone"], "pacerone": ["amiodarone"],
    "prilosec": ["omeprazole"], "nexium": ["esomeprazole"], "protonix": ["pantoprazole"],
    "pepcid": ["famotidine"],
    "zoloft": ["sertraline"], "prozac": ["fluoxetine"], "lexapro": ["escitalopram"],
    "celexa": ["citalopram"], "paxil": ["paroxetine"], "wellbutrin": ["bupropion"],
    "effexor": ["venlafaxine"], "cymbalta": ["duloxetine"], "desyrel": ["trazodone"],
    "xanax": ["alprazolam"], "valium": ["diazepam"], "ativan": ["lorazepam"],
    "klonopin": ["clonazepam"], "ambien": ["zolpidem"],
    "ultram": ["tramadol"], "oxycontin": ["oxycodone"], "percocet": ["oxycodone", "acetaminophen"],
    "vicodin": ["hydrocodone", "acetaminophen"], "norco": ["hydrocodone", "acetaminophen"],
    "synthroid": ["levothyroxine"], "levoxyl": ["levothyroxine"],
    "deltasone": ["prednisone"], "medrol": ["methylprednisolone"],
    "viagra": ["sildenafil"], "cialis": ["tadalafil"],
    "ventolin": ["albuterol"], "proair": ["albuterol"], "singulair": ["montelukast"],
    "zyrtec": ["cetirizine"], "claritin": ["loratadine"], "benadryl": ["diphenhydramine"],
    "allegra": ["fexofenadine"],
    "depakote": ["valproic acid"], "tegretol": ["carbamazepine"], "dilantin": ["phenytoin"],
    "keppra": ["levetiracetam"], "lamictal": ["lamotrigine"],
    "seroquel": ["quetiapine"], "risperdal": ["risperidone"], "zyprexa": ["olanzapine"],
    "abilify": ["aripiprazole"], "haldol": ["haloperidol"], "lithobid": ["lithium"],
    "flomax": ["tamsulosin"], "proscar": ["finasteride"],
    "januvia": ["sitagliptin"], "jardiance": ["empagliflozin"], "farxiga": ["dapagliflozin"],
    "ozempic": ["semaglutide"], "lantus": ["insulin glargine"],
    "zyloprim": ["allopurinol"], "colcrys": ["colchicine"],
    "fosamax": ["alendronate"], "imitrex": ["sumatriptan"],
    "adderall": ["amphetamine", "dextroamphetamine"], "ritalin": ["methylphenidate"],
    "sudafed": ["pseudoephedrine"], "mucinex": ["guaifenesin"],
    "plaquenil": ["hydroxychloroquine"], "trexall": ["methotrexate"],
    "nizoral": ["ketoconazole"], "sporanox": ["itraconazole"],
    "zyvox": ["linezolid"], "rifadin": ["rifampin"],
}


DDINTER_TO_US: dict[str, str] = {v: k for k, v in US_TO_DDINTER.items()}


def name_variants(name: str) -> list[str]:
    """Every spelling to try in DDInter for one ingredient: the name itself, then its US/INN twin."""
    n = name.strip().lower()
    out = [n]
    for alt in (US_TO_DDINTER.get(n), DDINTER_TO_US.get(n)):
        if alt and alt not in out:
            out.append(alt)
    return out


def canonical_name(name: str) -> str:
    """Map a DDInter/INN name back to the RxNorm (US) name RxGuard uses everywhere else."""
    n = name.strip().lower()
    return DDINTER_TO_US.get(n, n)
