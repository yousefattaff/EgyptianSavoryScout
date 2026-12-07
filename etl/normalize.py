"""Normalize messy OpenStreetMap and Overture city strings into canonical Egyptian cities."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

from etl.transform import place_from_coordinates

_ARABIC_DIACRITICS_RE = re.compile(r"[\u064b-\u065f\u0670\u0640]")
_ARABIC_SECTION_SUFFIX_RE = re.compile(
    r"(?:\s*\(?\s*(?:قسم|قريه|قرية|حي)\s*(?:\d+|اول|ثان|ثاني|ثالث|رابع)\s*\)?)+$"
)
_ARABIC_PREFIX_RE = re.compile(
    r"^(?:مركز|مدينه|مدينة|محافظه|محافظة|مديريه|مديرية|قريه|قرية|بندر|قسم\s+(?:اول|ثان|ثاني|ثالث|رابع|\d+))\s+"
)
_EN_ADMIN_SUFFIX_RE = re.compile(r"\s+(?:governorate|city)$", re.IGNORECASE)

# Canonical city mapping keyed by folded/lowercase normalized string.
# Values are (canonical_city, optional_area_override_if_source_is_district_or_new_city).
CANONICAL_CITIES: dict[str, tuple[str, str | None]] = {
    # Cairo & Greater Cairo suburbs
    "cairo": ("Cairo", None),
    "al qahirah": ("Cairo", None),
    "kahire": ("Cairo", None),
    "القاهره": ("Cairo", None),
    "القاهره الجديده": ("Cairo", "New Cairo"),
    "new cairo": ("Cairo", "New Cairo"),
    "sheraton el matar": ("Cairo", "Sheraton"),
    "helwan": ("Cairo", "Helwan"),
    "حلوان": ("Cairo", "Helwan"),
    "15 مايو": ("Cairo", "15 May City"),
    "15th of may": ("Cairo", "15 May City"),
    "التبين": ("Cairo", "El Tebbin"),
    "maadi": ("Cairo", "Maadi"),
    "المعادي": ("Cairo", "Maadi"),
    "حدائق العاصمه": ("Cairo", "Capital Gardens"),
    # Giza & 6th of October
    "giza": ("Giza", None),
    "al jizah": ("Giza", None),
    "aj jiza": ("Giza", None),
    "الجيزه": ("Giza", None),
    "جيزه": ("Giza", None),
    "ad duqqi": ("Giza", "Dokki"),
    "بولاق الدكرور": ("Giza", "Bulaq El Dakrour"),
    "اوسيم": ("Giza", "Osim"),
    "السادس من اكتوبر": ("Giza", "6th of October"),
    "البدرشين": ("Giza", "Badrashin"),
    "badrashin": ("Giza", "Badrashin"),
    "badrashen": ("Giza", "Badrashin"),
    "el badrshein": ("Giza", "Badrashin"),
    "العياط": ("Giza", "El Ayyat"),
    "الصف": ("Giza", "El Saff"),
    "el saff": ("Giza", "El Saff"),
    "اطفيح": ("Giza", "Atfih"),
    "atfih": ("Giza", "Atfih"),
    "dahshur": ("Giza", "Dahshur"),
    "minshat dahshur": ("Giza", "Dahshur"),
    "kafret nassar": ("Giza", "Haram"),
    # Alexandria
    "alexandria": ("Alexandria", None),
    "al iskandariyah": ("Alexandria", None),
    "الاسكندريه": ("Alexandria", None),
    "الاسكدنريه": ("Alexandria", None),
    "اسكندريه": ("Alexandria", None),
    "borg el arab": ("Alexandria", "Borg El Arab"),
    "abu qir": ("Alexandria", "Abu Qir"),
    "zahran mall": ("Alexandria", "Smouha"),
    # New satellite cities around Greater Cairo / Suez corridor
    "10th of ramadan": ("10th of Ramadan", None),
    "10 ramadan": ("10th of Ramadan", None),
    "العاشر من رمضان": ("10th of Ramadan", None),
    "al ashir min ramadan": ("10th of Ramadan", None),
    "obour": ("Obour", None),
    "el obour": ("Obour", None),
    "el obour ciity": ("Obour", None),
    "العبور": ("Obour", None),
    "badr": ("Badr City", None),
    "بدر": ("Badr City", None),
    "sadat": ("Sadat City", None),
    "السادات": ("Sadat City", None),
    "sadat new industrial": ("Sadat City", None),
    # Red Sea & Hurghada
    "hurghada": ("Hurghada", None),
    "hurgada": ("Hurghada", None),
    "الغردقه": ("Hurghada", None),
    "makadi bay": ("Hurghada", "Makadi Bay"),
    "soma bay": ("Hurghada", "Soma Bay"),
    "soma bay, abu soma": ("Hurghada", "Soma Bay"),
    "سومه باي": ("Hurghada", "Soma Bay"),
    "safaga": ("Safaga", None),
    "port safaga": ("Safaga", None),
    "marsa alam": ("Marsa Alam", None),
    "port ghalib": ("Marsa Alam", "Port Ghalib"),
    "port el ghalib": ("Marsa Alam", "Port Ghalib"),
    "quseir": ("El Quseir", None),
    "el quseir": ("El Quseir", None),
    "القصير": ("El Quseir", None),
    "ras gharib": ("Ras Gharib", None),
    "راس غارب": ("Ras Gharib", None),
    "جمشه": ("Red Sea", None),
    # South & North Sinai
    "sharm el sheikh": ("Sharm El Sheikh", None),
    "sharm al sheikh": ("Sharm El Sheikh", None),
    "sharm al shiekh": ("Sharm El Sheikh", None),
    "شرم الشيخ": ("Sharm El Sheikh", None),
    "dahab": ("Dahab", None),
    "دهب": ("Dahab", None),
    "لاجونا": ("Dahab", "Laguna"),
    "nuweiba": ("Nuweiba", None),
    "nueiba": ("Nuweiba", None),
    "نويبع": ("Nuweiba", None),
    "taba": ("Taba", None),
    "taba heights": ("Taba", "Taba Heights"),
    "طابا": ("Taba", None),
    "el tor": ("El Tor", None),
    "al tor": ("El Tor", None),
    "al tur": ("El Tor", None),
    "الطور": ("El Tor", None),
    "ras sudr": ("Ras Sudr", None),
    "ras sedr": ("Ras Sudr", None),
    "راس سدر": ("Ras Sudr", None),
    "abu rudeis": ("South Sinai", "Abu Rudeis"),
    "abu zenima": ("South Sinai", "Abu Zenima"),
    "سانت كاترين": ("Saint Catherine", None),
    "arish": ("Arish", None),
    "العريش": ("Arish", None),
    "rafah": ("Rafah", None),
    # Suez, Ismailia, Port Said & Ain Sokhna
    "suez": ("Suez", None),
    "السويس": ("Suez", None),
    "عتاقه": ("Suez", "Ataqah"),
    "شركه انابيب البترول": ("Suez", None),
    "qaryet el ganayin": ("Suez", "El Ganayen"),
    "az zafaranah": ("Ain Sokhna", "Zaafarana"),
    "ain sokhna": ("Ain Sokhna", None),
    "el ein el sokhna": ("Ain Sokhna", None),
    "العين السخنه": ("Ain Sokhna", None),
    "mountain view sokhna 2": ("Ain Sokhna", "Mountain View Sokhna"),
    "ismailia": ("Ismailia", None),
    "al ismailiya": ("Ismailia", None),
    "el ismailaia": ("Ismailia", None),
    "ismailieh": ("Ismailia", None),
    "الاسماعيليه": ("Ismailia", None),
    "الاسماعليه": ("Ismailia", None),
    "فايد": ("Ismailia", "Fayed"),
    "faid": ("Ismailia", "Fayed"),
    "fanara": ("Ismailia", "Fanara"),
    "التل الكبير": ("Ismailia", "El Tell El Kebir"),
    "التل الكبير الحماده امام السنترال": ("Ismailia", "El Tell El Kebir"),
    "القنطره غرب": ("Ismailia", "Qantara West"),
    "al qantarah gharb": ("Ismailia", "Qantara West"),
    "القنطره شرق": ("Ismailia", "Qantara East"),
    "el qassasin el qadima": ("Ismailia", "El Qassasin"),
    "port said": ("Port Said", None),
    "portsaid": ("Port Said", None),
    "بورسعيد": ("Port Said", None),
    "بور فؤاد": ("Port Said", "Port Fouad"),
    "قناه السويس": ("Port Said", None),
    # North Coast / Matrouh / Alamein / Siwa
    "el alamein": ("El Alamein", None),
    "alamein": ("El Alamein", None),
    "al alameen": ("El Alamein", None),
    "new el alamein": ("El Alamein", "New Alamein"),
    "العلمين": ("El Alamein", None),
    "مارينا": ("El Alamein", "Marina"),
    "مارينا العلمين السياحي": ("El Alamein", "Marina"),
    "marina alamein": ("El Alamein", "Marina"),
    "porto marina": ("El Alamein", "Porto Marina"),
    "بورتو جولف مارينا porto golf marina": ("El Alamein", "Porto Golf Marina"),
    "sidi abd el rahman": ("El Alamein", "Sidi Abdelrahman"),
    "sidi abd al rahman": ("El Alamein", "Sidi Abdelrahman"),
    "sidi abd ar rahman": ("El Alamein", "Sidi Abdelrahman"),
    "sidi abdar rahman": ("El Alamein", "Sidi Abdelrahman"),
    "سيدي عبد الرحمن sidi abdelrahman": ("El Alamein", "Sidi Abdelrahman"),
    "سيدي عبد الرحمن": ("El Alamein", "Sidi Abdelrahman"),
    "الامريه": ("Alexandria", "Amriya"),
    "al amriya": ("Alexandria", "Amriya"),
    "الواحات البحريه": ("Giza", "Bahariya Oasis"),
    "الشروق": ("Cairo", "El Shorouk"),
    "الابراهيميه": ("Sharqia", "El Ibrahimiya"),
    "el ibrahimiya": ("Sharqia", "El Ibrahimiya"),
    "كفر شكر": ("Qalyubia", "Kafr Shukr"),
    "kafr shukr": ("Qalyubia", "Kafr Shukr"),
    "الرحمانيه": ("Beheira", "El Rahmaniya"),
    "ras el barr": ("Ras El Bar", None),
    "هاسيندا وايت hacienda white": ("El Alamein", "Hacienda White"),
    "ستيلا سيدي عبد الرحمن": ("El Alamein", "Sidi Abdelrahman"),
    "مرسيليا بيتش 4 marseilia beach 4": ("El Alamein", "Marseilia Beach"),
    "مرسيليا بيتش 2": ("El Alamein", "Marseilia Beach"),
    "امواج": ("El Alamein", "Amwaj"),
    "سي شيل": ("El Alamein", "Seashell"),
    "north coast": ("El Alamein", "North Coast"),
    "sidi kreir": ("El Alamein", "Sidi Kreir"),
    "سيدي كرير للقوات المسلحه": ("El Alamein", "Sidi Kreir"),
    "marsa matruh": ("Marsa Matruh", None),
    "mersa matruh": ("Marsa Matruh", None),
    "مطروح": ("Marsa Matruh", None),
    "matrouh": ("Marsa Matruh", None),
    "sidi barrani": ("Marsa Matruh", "Sidi Barrani"),
    "الحمام": ("Marsa Matruh", "El Hammam"),
    "el hammam": ("Marsa Matruh", "El Hammam"),
    "al hammam": ("Marsa Matruh", "El Hammam"),
    "الضبعه": ("Marsa Matruh", "El Dabaa"),
    "ad dabah": ("Marsa Matruh", "El Dabaa"),
    "el daba": ("Marsa Matruh", "El Dabaa"),
    "fouka": ("Marsa Matruh", "Fouka"),
    "siwa": ("Siwa", None),
    "سيوه": ("Siwa", None),
    # Upper Egypt & Oases
    "luxor": ("Luxor", None),
    "الاقصر": ("Luxor", None),
    "القرنه الجديده": ("Luxor", "Qurna"),
    "armant": ("Luxor", "Armant"),
    "ارمنت": ("Luxor", "Armant"),
    "esna": ("Luxor", "Esna"),
    "اسنا": ("Luxor", "Esna"),
    "aswan": ("Aswan", None),
    "aswan 1": ("Aswan", None),
    "اسوان": ("Aswan", None),
    "ابو سمبل": ("Aswan", "Abu Simbel"),
    "edfu": ("Aswan", "Edfu"),
    "ادفو": ("Aswan", "Edfu"),
    "kom ombo": ("Aswan", "Kom Ombo"),
    "كوم امبو": ("Aswan", "Kom Ombo"),
    "daraw": ("Aswan", "Daraw"),
    "qena": ("Qena", None),
    "قنا": ("Qena", None),
    "nag hamadi": ("Qena", "Nag Hammadi"),
    "نجع حمادي": ("Qena", "Nag Hammadi"),
    "دشنا": ("Qena", "Dishna"),
    "dishna": ("Qena", "Dishna"),
    "قوص": ("Qena", "Qus"),
    "qus": ("Qena", "Qus"),
    "coptos": ("Qena", "Qift"),
    "naqada": ("Qena", "Naqada"),
    "abu tisht": ("Qena", "Abu Tesht"),
    "ابو طشت": ("Qena", "Abu Tesht"),
    "فرشوط": ("Qena", "Farshut"),
    "sohag": ("Sohag", None),
    "suhaj": ("Sohag", None),
    "سوهاج": ("Sohag", None),
    "tahta": ("Sohag", "Tahta"),
    "طهطا": ("Sohag", "Tahta"),
    "ساحل طهطا": ("Sohag", "Tahta"),
    "girga": ("Sohag", "Girga"),
    "جرجا": ("Sohag", "Girga"),
    "البلينا": ("Sohag", "El Balyana"),
    "tima": ("Sohag", "Tima"),
    "طما": ("Sohag", "Tima"),
    "المراغه": ("Sohag", "El Maragha"),
    "el maragha": ("Sohag", "El Maragha"),
    "اخميم": ("Sohag", "Akhmim"),
    "المنشاه": ("Sohag", "El Monshah"),
    "al manshah": ("Sohag", "El Monshah"),
    "جهينه الغربيه": ("Sohag", "Juhaynah"),
    "ساقلته": ("Sohag", "Saqulta"),
    "saqulta": ("Sohag", "Saqulta"),
    "dar as salam": ("Sohag", "Dar El Salam"),
    "asyut": ("Asyut", None),
    "assiut": ("Asyut", None),
    "new asyut": ("Asyut", "New Asyut"),
    "اسيوط": ("Asyut", None),
    "abnub": ("Asyut", "Abnub"),
    "ابنب": ("Asyut", "Abnub"),
    "ابنوب": ("Asyut", "Abnub"),
    "manfalut": ("Asyut", "Manfalut"),
    "منفلوط": ("Asyut", "Manfalut"),
    "el qusiya": ("Asyut", "El Qusiya"),
    "القوصيه": ("Asyut", "El Qusiya"),
    "abu tig": ("Asyut", "Abu Tig"),
    "ابوتيج": ("Asyut", "Abu Tig"),
    "ديروط": ("Asyut", "Dairut"),
    "صدفا": ("Asyut", "Sidfa"),
    "البداري": ("Asyut", "El Badari"),
    "الغنايم": ("Asyut", "El Ghanayem"),
    "ساحل سليم": ("Asyut", "Sahel Selim"),
    "sahil siliim": ("Asyut", "Sahel Selim"),
    "minya": ("Minya", None),
    "المنيا": ("Minya", None),
    "المنيا الجديده": ("Minya", "New Minya"),
    "minya university": ("Minya", "Minya University"),
    "mallawi": ("Minya", "Mallawi"),
    "ملوي": ("Minya", "Mallawi"),
    "samalut": ("Minya", "Samalut"),
    "سمالوط": ("Minya", "Samalut"),
    "bani mazar": ("Minya", "Bani Mazar"),
    "بني مزار": ("Minya", "Bani Mazar"),
    "maghaghah": ("Minya", "Maghagha"),
    "مغاغه": ("Minya", "Maghagha"),
    "abu qurqas": ("Minya", "Abu Qurqas"),
    "ابو قرقاص": ("Minya", "Abu Qurqas"),
    "مطاي": ("Minya", "Matay"),
    "matay": ("Minya", "Matay"),
    "دير مواس": ("Minya", "Deir Mawas"),
    "العدوه": ("Minya", "El Idwa"),
    "el idwa": ("Minya", "El Idwa"),
    "beni suef": ("Beni Suef", None),
    "bani suwayf": ("Beni Suef", None),
    "bani sweif": ("Beni Suef", None),
    "beni suweif": ("Beni Suef", None),
    "new beni suef": ("Beni Suef", "New Beni Suef"),
    "new bani suef": ("Beni Suef", "New Beni Suef"),
    "بني سويف": ("Beni Suef", None),
    "el wasta": ("Beni Suef", "El Wasta"),
    "الواسطي": ("Beni Suef", "El Wasta"),
    "ببا": ("Beni Suef", "Beba"),
    "beba": ("Beni Suef", "Beba"),
    "الفشن": ("Beni Suef", "El Fashn"),
    "سمسطا": ("Beni Suef", "Sumusta"),
    "اهناسيا": ("Beni Suef", "Ihnasya"),
    "fayoum": ("Fayoum", None),
    "faiyum": ("Fayoum", None),
    "madinet el faiyum": ("Fayoum", None),
    "medinat el fayoum": ("Fayoum", None),
    "الفيوم": ("Fayoum", None),
    "ibshaway": ("Fayoum", "Ibshaway"),
    "ibsheway": ("Fayoum", "Ibshaway"),
    "ابشواي": ("Fayoum", "Ibshaway"),
    "طاميه": ("Fayoum", "Tamiya"),
    "tamiya": ("Fayoum", "Tamiya"),
    "سنورس": ("Fayoum", "Sinnuris"),
    "يوسف الصديق": ("Fayoum", "Youssef El Seddik"),
    "new valley": ("New Valley", None),
    "الوادي الجديد": ("New Valley", None),
    "الواحات الخارجه": ("New Valley", "Kharga"),
    "el kharga": ("New Valley", "Kharga"),
    "al kharga": ("New Valley", "Kharga"),
    "الخرجه": ("New Valley", "Kharga"),
    "الخارجه": ("New Valley", "Kharga"),
    "الواحات الداخله": ("New Valley", "Dakhla"),
    "mut": ("New Valley", "Mut"),
    "baris": ("New Valley", "Baris"),
    # Delta governorates & major cities
    "mansoura": ("Mansoura", None),
    "el mansoura": ("Mansoura", None),
    "el mansura": ("Mansoura", None),
    "المنصوره": ("Mansoura", None),
    "ميت غمر": ("Mit Ghamr", None),
    "mit ghamr": ("Mit Ghamr", None),
    "دكرنس": ("Dikirnis", None),
    "dikirnis": ("Dikirnis", None),
    "جمصه": ("Gamasa", None),
    "gamasa": ("Gamasa", None),
    "السنبلاوين": ("El Senbellawein", None),
    "el senbellawein": ("El Senbellawein", None),
    "as sinbillawayn": ("El Senbellawein", None),
    "بلقاس": ("Dakahlia", "Bilqas"),
    "bilqas": ("Dakahlia", "Bilqas"),
    "شربين": ("Dakahlia", "Sherbin"),
    "اجا": ("Dakahlia", "Aga"),
    "aga": ("Dakahlia", "Aga"),
    "منيه النصر": ("Dakahlia", "Minyet El Nasr"),
    "minyet el nasr": ("Dakahlia", "Minyet El Nasr"),
    "menyet el nasr": ("Dakahlia", "Minyet El Nasr"),
    "المنزله": ("Dakahlia", "El Manzala"),
    "el manzala": ("Dakahlia", "El Manzala"),
    "نبروه": ("Dakahlia", "Nabaroh"),
    "nabaroh": ("Dakahlia", "Nabaroh"),
    "طلخا": ("Dakahlia", "Talkha"),
    "talkha": ("Dakahlia", "Talkha"),
    "تمي الامديد": ("Dakahlia", "Tamay El Amdid"),
    "بني عبيد": ("Dakahlia", "Bani Ubayd"),
    "الجماليه": ("Dakahlia", "El Gamaliya"),
    "المطريه": ("Dakahlia", "El Matareya"),
    "دقهليه": ("Dakahlia", None),
    "الدقهليه": ("Dakahlia", None),
    "dakahlia": ("Dakahlia", None),
    "damietta": ("Damietta", None),
    "damiette": ("Damietta", None),
    "دمياط": ("Damietta", None),
    "دمياط الجديده": ("Damietta", "New Damietta"),
    "dumyat al jadidah": ("Damietta", "New Damietta"),
    "madinet dumyat el gedida": ("Damietta", "New Damietta"),
    "new damietta": ("Damietta", "New Damietta"),
    "ميناء دمياط الجديد": ("Damietta", "New Damietta Port"),
    "راس البر": ("Ras El Bar", None),
    "ras el bar": ("Ras El Bar", None),
    "فارسكور": ("Damietta", "Faraskur"),
    "faraskur": ("Damietta", "Faraskur"),
    "كفر سعد": ("Damietta", "Kafr Saad"),
    "الزرقا": ("Damietta", "El Zarqa"),
    "tanta": ("Tanta", None),
    "طنطا": ("Tanta", None),
    "المحله الكبري": ("El Mahalla El Kubra", None),
    "el mahalla el kubra": ("El Mahalla El Kubra", None),
    "al mahallah al kubra": ("El Mahalla El Kubra", None),
    "mahalla kubra": ("El Mahalla El Kubra", None),
    "كفر الزيات": ("Gharbia", "Kafr El Zayat"),
    "kafr az zayat": ("Gharbia", "Kafr El Zayat"),
    "سمنود": ("Gharbia", "Samannud"),
    "samannud": ("Gharbia", "Samannud"),
    "زفتي": ("Gharbia", "Zifta"),
    "zifta": ("Gharbia", "Zifta"),
    "السنطه": ("Gharbia", "El Santa"),
    "el santa": ("Gharbia", "El Santa"),
    "بسيون": ("Gharbia", "Basyun"),
    "basyun": ("Gharbia", "Basyun"),
    "قطور": ("Gharbia", "Qutur"),
    "qutur": ("Gharbia", "Qutur"),
    "qotur": ("Gharbia", "Qutur"),
    "الغربيه": ("Gharbia", None),
    "gharbia": ("Gharbia", None),
    "gharbiyya": ("Gharbia", None),
    "kafr el sheikh": ("Kafr El Sheikh", None),
    "kafr el shaikh": ("Kafr El Sheikh", None),
    "kafr ash shaykh": ("Kafr El Sheikh", None),
    "كفر الشيخ": ("Kafr El Sheikh", None),
    "كفرالشيخ": ("Kafr El Sheikh", None),
    "دسوق": ("Desouk", None),
    "desouk": ("Desouk", None),
    "بيلا": ("Kafr El Sheikh", "Biyala"),
    "biyala": ("Kafr El Sheikh", "Biyala"),
    "فوه": ("Kafr El Sheikh", "Fowa"),
    "fowa": ("Kafr El Sheikh", "Fowa"),
    "البرلس": ("Kafr El Sheikh", "Burullus"),
    "بلطيم": ("Kafr El Sheikh", "Baltim"),
    "مصيف بلطيم": ("Kafr El Sheikh", "Baltim"),
    "baltim": ("Kafr El Sheikh", "Baltim"),
    "مطوبس": ("Kafr El Sheikh", "Metoubes"),
    "سيدي سالم": ("Kafr El Sheikh", "Sidi Salem"),
    "الحامول": ("Kafr El Sheikh", "El Hamul"),
    "el hamul": ("Kafr El Sheikh", "El Hamul"),
    "قلين": ("Kafr El Sheikh", "Qallin"),
    "الرياض": ("Kafr El Sheikh", "El Riyad"),
    "shibin el kom": ("Shibin El Kom", None),
    "shebin al kom": ("Shibin El Kom", None),
    "shibin al kawm": ("Shibin El Kom", None),
    "شبين الكوم": ("Shibin El Kom", None),
    "menouf": ("Monufia", "Menouf"),
    "minuf": ("Monufia", "Menouf"),
    "منوف": ("Monufia", "Menouf"),
    "اشمون": ("Monufia", "Ashmun"),
    "ashmun": ("Monufia", "Ashmun"),
    "الباجور": ("Monufia", "El Bagour"),
    "el bagur": ("Monufia", "El Bagour"),
    "تلا": ("Monufia", "Tala"),
    "tala": ("Monufia", "Tala"),
    "الشهداء": ("Monufia", "El Shohada"),
    "el shohada": ("Monufia", "El Shohada"),
    "بركه السبع": ("Monufia", "Birket El Sab"),
    "birket el sab": ("Monufia", "Birket El Sab"),
    "قويسنا": ("Quesna", None),
    "quwaysina": ("Quesna", None),
    "سرس الليان": ("Monufia", "Sirs El Layan"),
    "المنوفيه": ("Monufia", None),
    "monufia": ("Monufia", None),
    "zagazig": ("Zagazig", None),
    "az zagazig": ("Zagazig", None),
    "الزقازيق": ("Zagazig", None),
    "بلبيس": ("Belbeis", None),
    "belbeis": ("Belbeis", None),
    "فاقوس": ("Faqous", None),
    "faqous": ("Faqous", None),
    "ابو كبير": ("Sharqia", "Abu Kabir"),
    "abu kabir": ("Sharqia", "Abu Kabir"),
    "ابو حماد": ("Sharqia", "Abu Hammad"),
    "abu hammad": ("Sharqia", "Abu Hammad"),
    "منيا القمح": ("Sharqia", "Minya El Qamh"),
    "minya el qamh": ("Sharqia", "Minya El Qamh"),
    "markaz minya al qamh": ("Sharqia", "Minya El Qamh"),
    "ديرب نجم": ("Sharqia", "Diarb Negm"),
    "ديرب نجم البلد": ("Sharqia", "Diarb Negm"),
    "diarb negm": ("Sharqia", "Diarb Negm"),
    "كفر صقر": ("Sharqia", "Kafr Saqr"),
    "kafr saqr": ("Sharqia", "Kafr Saqr"),
    "ههيا": ("Sharqia", "Hehia"),
    "hehia": ("Sharqia", "Hehia"),
    "الحسينيه": ("Sharqia", "El Huseiniya"),
    "el huseiniya": ("Sharqia", "El Huseiniya"),
    "al husayniyah": ("Sharqia", "El Huseiniya"),
    "مشتول السوق": ("Sharqia", "Mashtool El Souq"),
    "اولاد صقر": ("Sharqia", "Awlad Saqr"),
    "القنايات": ("Sharqia", "El Qanayat"),
    "القرين": ("Sharqia", "El Qurein"),
    "الشرقيه": ("Sharqia", None),
    "sharqia": ("Sharqia", None),
    "al sharqia": ("Sharqia", None),
    "banha": ("Banha", None),
    "benha": ("Banha", None),
    "بنها": ("Banha", None),
    "bandar banha": ("Banha", None),
    "قليوب": ("Qalyub", None),
    "qalyub": ("Qalyub", None),
    "qaliub": ("Qalyub", None),
    "طوخ": ("Toukh", None),
    "toukh": ("Toukh", None),
    "القناطر الخيريه": ("Qalyubia", "Qanatir"),
    "al qanatir al khayriyah": ("Qalyubia", "Qanatir"),
    "شبين القناطر": ("Qalyubia", "Shibin El Qanater"),
    "shibin el qanater": ("Qalyubia", "Shibin El Qanater"),
    "shibin al qanatir": ("Qalyubia", "Shibin El Qanater"),
    "الخانكه": ("Qalyubia", "El Khanka"),
    "el khanka": ("Qalyubia", "El Khanka"),
    "قها": ("Qalyubia", "Qaha"),
    "qaha": ("Qalyubia", "Qaha"),
    "الخصوص": ("Qalyubia", "El Khusus"),
    "القليوبيه": ("Qalyubia", None),
    "al qalyubiya": ("Qalyubia", None),
    "qalyubia": ("Qalyubia", None),
    "damanhur": ("Damanhur", None),
    "damanhour": ("Damanhur", None),
    "دمنهور": ("Damanhur", None),
    "كفر الدوار": ("Kafr El Dawar", None),
    "kafr al dawar": ("Kafr El Dawar", None),
    "kafr el dauwar": ("Kafr El Dawar", None),
    "ايتاي البارود": ("Beheira", "Itay El Barud"),
    "itay al barud": ("Beheira", "Itay El Barud"),
    "كوم حماده": ("Beheira", "Kom Hamada"),
    "kom hamada": ("Beheira", "Kom Hamada"),
    "رشيد": ("Beheira", "Rashid"),
    "rashid": ("Beheira", "Rashid"),
    "ادكو": ("Beheira", "Idku"),
    "idku": ("Beheira", "Idku"),
    "ابو حمص": ("Beheira", "Abu Hummus"),
    "ابوحمص": ("Beheira", "Abu Hummus"),
    "abu humus": ("Beheira", "Abu Hummus"),
    "ابو المطامير": ("Beheira", "Abu El Matamir"),
    "abu el matamir": ("Beheira", "Abu El Matamir"),
    "المحموديه": ("Beheira", "El Mahmoudiya"),
    "الدلنجات": ("Beheira", "El Delengat"),
    "حوش عيسي": ("Beheira", "Hosh Essa"),
    "النوباريه الجديده": ("Beheira", "New Nubariya"),
    "medinet el nubariya": ("Beheira", "New Nubariya"),
    "وادي النطرون": ("Beheira", "Wadi El Natrun"),
    "wadi el natron": ("Beheira", "Wadi El Natrun"),
    "madinat wadi an natrun": ("Beheira", "Wadi El Natrun"),
    "البحيره": ("Beheira", None),
    "beheira": ("Beheira", None),
    "lake": ("Beheira", None),
    "red sea": ("Red Sea", None),
    "البحر الاحمر": ("Red Sea", None),
    "south sinai": ("South Sinai", None),
    "جنوب سيناء": ("South Sinai", None),
    "north sinai": ("North Sinai", None),
    "شمال سيناء": ("North Sinai", None),
}

_FALLBACK_CITY_MARKERS = {"egypt", "eg", ""}
_ADMIN_COORD_MARKERS = {"egypt", "eg", "", "red sea", "south sinai", "north sinai"}


def _strip_accents(value: str) -> str:
    """Fold Latin accents/backticks while keeping Arabic letters intact."""
    out: list[str] = []
    for ch in value:
        if "\u0600" <= ch <= "\u06ff":
            out.append(ch)
        else:
            decomposed = unicodedata.normalize("NFKD", ch)
            for part in decomposed:
                if unicodedata.category(part) != "Mn":
                    out.append(part)
    text = "".join(out)
    for ch in ("`", "’", "‘", "ʻ", "ʿ", "ʾ", "'"):
        text = text.replace(ch, "")
    return text


def _fold_city_key(raw: str) -> str:
    """Normalize a noisy OSM/Overture city string into a canonical lookup key."""
    text = _ARABIC_DIACRITICS_RE.sub("", raw.strip())
    text = _strip_accents(text).casefold()
    text = (
        text.replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
        .replace("ٱ", "ا")
        .replace("ى", "ي")
        .replace("ة", "ه")
    )
    text = text.replace("-", " ")
    text = re.sub(r"\s+", " ", text).strip()
    text = _ARABIC_SECTION_SUFFIX_RE.sub("", text).strip()
    text = _ARABIC_PREFIX_RE.sub("", text).strip()
    text = _ARABIC_PREFIX_RE.sub("", text).strip()
    text = _EN_ADMIN_SUFFIX_RE.sub("", text).strip()
    return re.sub(r"\s+", " ", text).strip()


def normalize_city_and_area(
    city: str,
    area: str,
    latitude: float | None = None,
    longitude: float | None = None,
) -> tuple[str, str]:
    """Return (canonical_city, area) for one restaurant record."""
    raw_city = (city or "").strip()
    raw_area = (area or "").strip()

    key = _fold_city_key(raw_city)
    mapped = CANONICAL_CITIES.get(key)
    if mapped is not None:
        canon_city, area_override = mapped
        if area_override and not raw_area:
            raw_area = area_override
        elif not raw_area and key.startswith("sidi abd"):
            raw_area = "Sidi Abdelrahman"
        raw_city = canon_city
    else:
        # Try stripping comma-separated governorate suffixes like "El Alamein, Matruh"
        if "," in key:
            head = key.split(",", 1)[0].strip()
            mapped_head = CANONICAL_CITIES.get(head)
            if mapped_head is not None:
                raw_city, head_area = mapped_head
                if head_area and not raw_area:
                    raw_area = head_area

    if latitude is not None and longitude is not None:
        if (
            raw_city.casefold() in _ADMIN_COORD_MARKERS
            or _fold_city_key(raw_city) not in CANONICAL_CITIES
        ):
            coord_city, coord_area = place_from_coordinates(raw_city, raw_area, latitude, longitude)
            if coord_city and coord_city.casefold() not in _FALLBACK_CITY_MARKERS:
                raw_city = coord_city
                raw_area = coord_area

    if raw_city.casefold() in _FALLBACK_CITY_MARKERS:
        raw_city = "Egypt"

    if raw_area.casefold() == raw_city.casefold():
        raw_area = ""

    return raw_city, raw_area


def _rewrite_description(record: dict, new_city: str, new_area: str, new_location: str) -> str:
    """Update leading location summary inside description without dropping street/hours metadata."""
    name = (record.get("name") or "").strip()
    cuisine = (record.get("cuisine") or "Restaurant").strip()
    desc = (record.get("description") or "").strip()
    header = f"{name} — {cuisine} in {new_location}."
    if not desc:
        return header

    match = re.match(r"^.+?\s+—\s+.+?\s+in\s+[^.]+\.(?:\s*(.*))?$", desc, flags=re.DOTALL)
    if match:
        tail = (match.group(1) or "").strip()
        return f"{header} {tail}".strip()
    return desc


def normalize_record(record: dict) -> dict:
    """Return a normalized copy of one restaurant record."""
    out = dict(record)
    lat = out.get("latitude")
    lon = out.get("longitude")
    try:
        lat_f = float(lat) if lat is not None else None
        lon_f = float(lon) if lon is not None else None
    except (TypeError, ValueError):
        lat_f, lon_f = None, None

    new_city, new_area = normalize_city_and_area(
        str(out.get("city") or ""),
        str(out.get("area") or ""),
        lat_f,
        lon_f,
    )
    new_location = f"{new_area}, {new_city}" if new_area else new_city
    out["city"] = new_city
    out["area"] = new_area
    out["location"] = new_location
    out["description"] = _rewrite_description(out, new_city, new_area, new_location)
    return out


def normalize_catalog(records: list[dict]) -> tuple[list[dict], dict[str, object]]:
    """Normalize an entire catalog and return summary statistics."""
    raw_cities = {(r.get("city") or "").strip() for r in records if (r.get("city") or "").strip()}
    cleaned: list[dict] = []
    changed = 0
    for record in records:
        norm = normalize_record(record)
        if norm.get("city") != record.get("city") or norm.get("area") != record.get("area"):
            changed += 1
        cleaned.append(norm)

    clean_counts = Counter(
        (r.get("city") or "").strip() for r in cleaned if (r.get("city") or "").strip()
    )
    stats = {
        "total_records": len(cleaned),
        "raw_unique_cities": len(raw_cities),
        "clean_unique_cities": len(clean_counts),
        "normalized_rows": changed,
        "top_cities": dict(clean_counts.most_common(25)),
    }
    return cleaned, stats
