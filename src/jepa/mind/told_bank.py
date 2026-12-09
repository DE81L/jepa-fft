"""Word pools and templates for ``jepa.mind.data.ToldWorld``. Data only: no logic lives here.

Template syntax, rendered by ``data.render``:

    [first|third]   the left branch when the subject is the speaker, the right one otherwise.
                    Verb agreement is written out this way ("[live|lives]"), never computed.
    {S} {s}         the subject, sentence-initial and mid-sentence: "I" / "My sister" / "Anna"
    {P} {p}         its possessive: "My" / "my sister's" / "Anna's"
    {o}             its object form: "me" / "my sister" / "Anna"
    {my} {My}       a possessive that refers *back* to the subject: "my" / "her" / "his" /
                    "their" / "its". Never {p} for this: "my sister lost my sister's keys".
    {oo}            an object pronoun that refers *back* to the subject: "me" / "her" / "him" /
                    "them" / "it". {o} names the subject and is only for its first mention.
    {v} {V}         the value, as is and with its first letter capitalised (sentence-initial)
    {a} {A}         the indefinite article the value takes: "a nurse", "an architect"
    {x} {ax}        an auxiliary word (the pet's species) and its article

The conversational layer at the foot of this file adds {v2} {V2} {a2} {A2} (a second value),
{sp} (a subject pronoun referring back: "she", "they") and {time}; see the comment there.

Rules the templates keep, because the tests check them on every rendering: no subject
pronoun for a third person (no gender is assumed beyond {my}); every template of an
attribute means the same thing, so any question template is answered by any statement
template; a value-initial template uses {V}; nothing here contains a digit or a first name.

Spelling is British with a few American variants on purpose ("favorite"): users write both.
"""
from __future__ import annotations

# ----- people ---------------------------------------------------------------------------------
# Gender is carried only so that {my} can be "her" or "his"; a name in neither list gets "their".
# Names that are also ordinary words, places or parts of a value elsewhere in this file are
# removed by ``ToldWorld`` at build time, so the lists can afford to be inclusive.

FEMALE_NAMES = """
Aaliyah Abena Adaeze Adele Adriana Agnieszka Aiko Aisha Akira Alba Alejandra Alessia Alina Alma Amara Amina
Amira Anahi Anaya Anika Anja Annika Anouk Antonella Anya Aroha Asel Ashanti Astrid Ayaka Ayesha Aylin
Beatriz Bianca Birgit Bisi Blessing Brigitte Bronwen Camila Carlota Carmela Catalina Cecilia Chiamaka Chidinma
Chioma Citlali Clara Claudia Constanza Dagny Dalia Daniela Danuta Daria Deepika Delphine Dilnoza Dina Divya
Dolores Dominika Ebele Edda Efua Eilidh Ekaterina Eleni Elif Elin Eliska Elodie Elsa Emese Emiko Emine
Esperanza Estelle Eszter Eun-ji Fadila Farah Fatima Fatou Federica Fernanda Fiadh Fiona Folake Francesca Freya
Gabriela Galina Ginevra Giulia Gloria Greta Gudrun Gulnara Habiba Hadiza Halima Hana Hanako Haruka Hatice
Hedda Heidi Helga Hyun-ju Ifeoma Ilse Imani Inaya Ines Ingrid Ioana Irina Isadora Isla Ivana Jacinta
Jamila Jana Jelena Ji-woo Jimena Jovana Juliana Justyna Kaia Kalinda Kamala Karin Katarzyna Kavita Keiko
Khadija Kinga Kirra Kiri Klara Kseniya Laila Lakshmi Larissa Latifa Leilani Lenka Leonie Leticia Lieke
Ligaya Liesel Lilja Lina Linnea Liv Ljiljana Lorena Lucia Ludmila Luisa Madhuri Magdalena Mahnaz Maite
Malika Malin Manon Marama Mareike Margaux Mariam Mariana Marisol Marta Martina Masako Maya Meera Mehwish
Mei Meiling Mele Mercedes Merete Mia Michiko Mihaela Milagros Milena Min-ji Mirela Miriam Misaki Moana
Monique Nadia Nadine Naledi Nalani Naomi Nasrin Natalia Nayeli Neha Ngozi Nia Nicoleta Nikita Nilufar
Nina Ninh Nkechi Noa Noor Nour Nuria Nyokabi Oksana Olga Olivia Oluchi Oona Orla Paloma Paola Parisa
Parvati Patricia Paulina Petra Pilar Pooja Priya Rabia Rachida Radhika Rahel Ramona Rania Raquel Reina
Renata Rhiannon Rin Rocio Rosalia Roxana Rukmini Runa Saanvi Sabine Sadia Saida Sakura Salma Samira
Sandra Sanna Saoirse Sara Sarika Saskia Selin Seo-yeon Shabnam Shirin Shreya Sienna Signe Silvia Simone
Sina Siobhan Sofie Solveig Soraya Stella Sunita Svetlana Tahira Talia Tamar Tamara Tanvi Tatiana
Teodora Teuila Thandiwe Thanh Thea Tiva Tomoko Tove Tsering Uma Ursula Valentina Valeria Vanya Varvara
Vesna Viktoria Vilma Wanjiru Wilhelmina Xiadani Ximena Xochitl Yara Yasmin Yetunde Yoko Yuki Yuna Yusra
Zahra Zainab Zaneta Zara Zehra Zeynep Zofia Zsofia Zuzana
""".split()

MALE_NAMES = """
Aarav Abdullah Abebe Adebayo Adrien Agustin Ahmad Akio Akin Alasdair Alberto Aleksander Alejandro Alessandro
Alexei Alfonso Alvaro Amadou Amir Anand Anders Andile Andrei Andres Angus Anselm Anton Antonio Anwar Arash
Aritz Arjun Armando Arnav Arne Artem Arturo Asher Ashok Aslan Ayaan Aziz Babajide Baraka Bartosz Bashir
Bastian Benedikt Benoit Bilal Bjorn Bogdan Boris Branko Bruno Caetano Callum Camilo Casimir Cedric Cem
Chidi Chinedu Ciaran Cormac Cristian Dae-jung Dag Damian Darius Dawit Deepak Dejan Dimitri Diogo Dmitri
Dominik Dong-hyun Eamon Ebo Edmundo Eduardo Efosa Einar Ejike Elias Emeka Emil Emre Enrique Enzo Erik
Esteban Etienne Ezequiel Fabrizio Faisal Farid Federico Felipe Femi Ferran Filip Finlay Florian Fumio
Gael Gaspard Gaurav Gerard Gianluca Giorgos Goran Gonzalo Gunnar Gustavo Habib Hakan Hamza Hamid Haruto
Hassan Hector Helmut Hemi Hendrik Hideo Hiroshi Hoang Horacio Hugo Hussein Ibrahim Idris Ifeanyi Ignacio
Ikaika Ilya Imran Inti Ioan Ismail Istvan Itzal Ivan Jabari Jacek Jae-won Jamal Jarrah Javier Jedda Jens
Jeroen Jin-ho Joaquin Johan Jomo Jorge Jovan Juan Julien Jun Kaito Kalani Kamal Karim Kazuki Keanu
Kenji Khalid Kofi Koji Konstantin Krzysztof Kwabena Kwame Lars Laszlo Leandro Leif Lennart Leonardo
Levan Liang Lorenzo Luca Lucas Luka Lukas Maciej Magnus Mahmoud Malik Manoj Manuel Marcelo Marek Marius
Mateo Mateusz Matias Matthias Mehdi Mehmet Meleki Mikhail Milan Minh Mirko Mohammed Moritz Mustafa
Nabil Naoki Naveen Nawat Ndidi Nels Niall Nicolas Nikhil Nikolai Nils Nuno Obinna Oisin Olaf Oleg
Olumide Omar Onur Orhan Osvaldo Otto Pablo Padraig Paolo Pavel Pedro Piotr Prakash Przemek Quang Rafael
Raghav Rahim Rajesh Ramon Rashid Rasmus Raul Reza Ricardo Rohan Roland Roman Ruben Rui Ryo Salman
Salvador Samir Sandeep Santiago Sanjay Sebastian Sefa Sekou Selim Sergei Sergio Shinji Siddharth Sigurd
Simeon Sione Soren Stefan Stellan Suleiman Sung-min Sven Taavi Tadeusz Takeshi Tama Tane Tarek Tariq
Tavita Tendai Teodor Thabo Thiago Tiago Tobias Tomas Torsten Tuan Uchenna Ulrich Umar Vaclav Valentin
Vasil Vikram Viktor Vincenzo Vladimir Waleed Wiremu Wojciech Xavier Yahto Yannick Yaw Yerlan Yosef
Yousef Yuto Yusuf Zaid Zbigniew Zdenek Zoltan Zubair
""".split()

# Pet names are their own pool. Many are ordinary words on purpose (people do call a dog
# Biscuit); the build-time screen drops any that collide with a value or a template word.
PET_NAMES = """
Archie Bandit Banjo Barkley Baxter Beans Benji Bingo Biscotti Blu Bodhi Bonzo Boots Bramble Brisket
Bruiser Bubbles Buckley Buddy Bumble Buster Cheddar Chewie Chipper Churro Cleo Clover Coco Comet Cosmo
Cricket Crumpet Dash Dexter Diesel Dobby Domino Doodle Dottie Dumpling Dusty Echo Elmo Fang Fennel Fidget
Figaro Flapjack Fletcher Flick Frodo Fudge Gadget Gizmo Gnocchi Goose Gremlin Gus Hobbes Hopper Huck
Inky Jasper Jellybean Jinx Juno Kiki Kipper Kodiak Koda Lentil Loki Lulu Macaroon Maple Marbles Mango
Marlowe Meatball Merlin Midge Milo Mischief Mittens Mochi Moose Mopsy Muffin Murphy Nacho Nibbles Niko
Noodle Nugget Nutmeg Obi Oreo Otis Pablo Paddington Panko Peaches Peanut Pebbles Pickle Pippin Pixel
Podge Popcorn Pretzel Pudding Puck Pumpkin Quill Radar Ravioli Remy Rocket Rolo Roo Rufus Rusty Sable
Sassy Scooter Scout Scruffy Simba Skipper Smokey Smudge Snickers Socks Sooty Spud Sprout Squeak Stitch
Sushi Taco Tango Tater Teddy Thistle Tigger Toffee Tofu Truffle Tucker Twiglet Waffles Wasabi Whiskers
Widget Wiggles Winston Wombat Yoshi Ziggy Zippy Zorro Zuko
""".split()

# ----- relations ---------------------------------------------------------------------------------
# (phrase after "my", gender for {my}: "f", "m" or None for "their"). Relations are a closed
# class and are shared by every split, like "the" is; what is held out is names, values and
# templates. The manifest records this.

RELATIONS = [
    ("sister", "f"), ("brother", "m"), ("mother", "f"), ("father", "m"), ("mum", "f"), ("dad", "m"),
    ("wife", "f"), ("husband", "m"), ("daughter", "f"), ("son", "m"), ("girlfriend", "f"), ("boyfriend", "m"),
    ("grandmother", "f"), ("grandfather", "m"), ("grandma", "f"), ("grandpa", "m"), ("aunt", "f"), ("uncle", "m"),
    ("niece", "f"), ("nephew", "m"), ("older sister", "f"), ("younger sister", "f"), ("older brother", "m"),
    ("younger brother", "m"), ("twin sister", "f"), ("twin brother", "m"), ("stepmother", "f"), ("stepfather", "m"),
    ("mother-in-law", "f"), ("father-in-law", "m"), ("sister-in-law", "f"), ("brother-in-law", "m"),
    ("godmother", "f"), ("godfather", "m"),
    ("cousin", None), ("partner", None), ("boss", None), ("manager", None), ("neighbour", None), ("best friend", None),
    ("roommate", None), ("flatmate", None), ("dentist", None), ("doctor", None), ("landlord", None), ("colleague", None),
    ("coworker", None), ("mentor", None), ("accountant", None), ("therapist", None), ("personal trainer", None),
    ("babysitter", None), ("business partner", None), ("old school friend", None), ("next-door neighbour", None),
    ("friend", None), ("classmate", None), ("teammate", None), ("tutor", None), ("hairdresser", None),
]

# Pets are subjects too ("my dog", "my cat Mochi"), with their own attributes. {my} is "its".
# No "puppy" or "kitten": these are subjects with an age, and "my kitten is 17" reads as a bug.
# Both stay in PET_KINDS, where they are only the species word of "I have a puppy named Rex".
PET_RELATIONS = ["dog", "cat", "rabbit", "parrot", "hamster", "guinea pig", "tortoise", "horse"]

# The species word inside a person's pet_name statement: "I have a {x} named {v}."
PET_KINDS = ["dog", "cat", "rabbit", "parrot", "hamster", "guinea pig", "tortoise", "ferret", "budgie",
             "kitten", "puppy", "goldfish", "gecko", "horse", "cockatiel", "hedgehog"]


def _lines(block: str) -> list[str]:
    """One value per line or per ';', so multi-word values need no quoting."""
    return [v.strip() for chunk in block.strip().splitlines() for v in chunk.split(";") if v.strip()]


# ----- places ---------------------------------------------------------------------------------------
# No value contains a full stop ("St. Louis" is out): a stop inside a fact would make the
# sentence look like two to anything downstream that splits.

CITIES = _lines("""
Aarhus; Aberdeen; Abidjan; Abu Dhabi; Abuja; Accra; Addis Ababa; Adelaide; Agadir; Ahmedabad; Albuquerque; Aleppo
Algiers; Alicante; Almaty; Amman; Amsterdam; Anchorage; Ankara; Antananarivo; Antwerp; Arequipa; Asheville; Ashgabat
Asmara; Astana; Asuncion; Athens; Atlanta; Auckland; Baghdad; Baku; Baltimore; Bamako; Bandung; Bangalore; Bangkok
Barcelona; Bari; Barranquilla; Basel; Beirut; Belfast; Belgrade; Belo Horizonte; Bergen; Berlin; Bern; Bilbao
Birmingham; Bishkek; Bogota; Boise; Bologna; Bordeaux; Boston; Brasilia; Bratislava; Bremen; Brisbane; Bristol
Brno; Bruges; Brussels; Bucharest; Budapest; Buenos Aires; Buffalo; Bulawayo; Busan; Cairns; Cairo; Calgary; Cali
Canberra; Cape Town; Caracas; Cardiff; Cartagena; Casablanca; Cebu; Chengdu; Chennai; Chiang Mai; Chicago; Chisinau
Christchurch; Cincinnati; Cleveland; Cluj-Napoca; Cochabamba; Cologne; Colombo; Copenhagen; Cordoba; Cork; Cotonou
Cusco; Da Nang; Dakar; Dallas; Damascus; Dar es Salaam; Darwin; Davao; Debrecen; Delhi; Denver; Detroit; Dhaka
Doha; Dortmund; Dresden; Dubai; Dublin; Dubrovnik; Dunedin; Durban; Dushanbe; Dusseldorf; Edinburgh; Edmonton
Eindhoven; El Paso; Entebbe; Esfahan; Faisalabad; Fez; Fortaleza; Frankfurt; Freetown; Fukuoka; Funchal; Gaborone
Galway; Gdansk; Geneva; Genoa; Ghent; Glasgow; Gothenburg; Granada; Graz; Guadalajara; Guangzhou; Guatemala City
Guayaquil; Haifa; Halifax; Hamburg; Hamilton; Hangzhou; Hanoi; Harare; Havana; Helsinki; Hiroshima; Ho Chi Minh City
Hobart; Hong Kong; Honolulu; Houston; Hyderabad; Ibadan; Incheon; Indianapolis; Innsbruck; Islamabad; Istanbul; Izmir
Jaipur; Jakarta; Jeddah; Johannesburg; Kabul; Kampala; Kano; Kansas City; Kaohsiung; Karachi; Kathmandu; Katowice
Kazan; Khartoum; Kigali; Kingston; Kinshasa; Kobe; Kochi; Kolkata; Krakow; Kuala Lumpur; Kumasi; Kuwait City; Kyiv
Kyoto; La Paz; Lagos; Lahore; Las Vegas; Lausanne; Leeds; Leipzig; Libreville; Lille; Lilongwe; Lima; Limerick
Linz; Lisbon; Liverpool; Ljubljana; Lodz; Lome; London; Los Angeles; Luanda; Lublin; Lucerne; Lusaka; Luxembourg City
Lviv; Lyon; Macau; Madrid; Malaga; Malmo; Managua; Manaus; Manchester; Mandalay; Manila; Maputo; Maracaibo; Marrakesh
Marseille; Mashhad; Medellin; Melbourne; Memphis; Mendoza; Merida; Mexico City; Miami; Milan; Milwaukee; Minneapolis
Minsk; Mombasa; Monrovia; Monterrey; Montevideo; Montreal; Moscow; Mumbai; Munich; Muscat; Nagoya; Nairobi; Nantes
Naples; Nashville; Newcastle; New Orleans; New York; Nice; Nicosia; Niamey; Nottingham; Nouakchott; Novosibirsk
Nuremberg; Oaxaca; Odense; Odesa; Oklahoma City; Omaha; Oran; Osaka; Oslo; Ottawa; Ouagadougou; Oulu; Oxford
Palermo; Panama City; Paramaribo; Patna; Perth; Peshawar; Philadelphia; Phnom Penh; Phoenix; Pittsburgh; Plovdiv
Podgorica; Port Louis; Port Moresby; Port of Spain; Portland; Porto; Porto Alegre; Poznan; Prague; Pretoria; Pristina
Puebla; Pune; Punta Arenas; Pyongyang; Quebec City; Quito; Rabat; Raleigh; Rangoon; Recife; Reykjavik; Riga
Rio de Janeiro; Riyadh; Rosario; Rotterdam; Sacramento; Salt Lake City; Salvador; Salzburg; Samarkand; San Antonio
San Diego; San Francisco; San Juan; San Salvador; Sanaa; Santa Cruz; Santo Domingo; Sao Paulo; Sapporo; Sarajevo
Saskatoon; Seattle; Sendai; Seoul; Seville; Shanghai; Sheffield; Shenzhen; Shiraz; Singapore; Skopje; Split
Stavanger; Stockholm; Strasbourg; Stuttgart; Surabaya; Suva; Taipei; Tallinn; Tampa; Tampere; Tangier; Tashkent
Tbilisi; Tegucigalpa; Tehran; Tel Aviv; Thessaloniki; Thimphu; Tijuana; Timisoara; Tirana; Tokyo; Toronto; Toulouse
Trieste; Tripoli; Tromso; Trondheim; Tucson; Tunis; Turin; Turku; Ulaanbaatar; Uppsala; Utrecht; Valencia; Valletta
Valparaiso; Vancouver; Varna; Venice; Veracruz; Verona; Vienna; Vientiane; Vilnius; Vladivostok; Warsaw; Wellington
Windhoek; Winnipeg; Wroclaw; Wuhan; Xiamen; Yangon; Yaounde; Yekaterinburg; Yerevan; Yokohama; Zagreb; Zanzibar
Zaragoza; Zurich
""")

COUNTRIES = _lines("""
Albania; Algeria; Angola; Argentina; Armenia; Australia; Austria; Azerbaijan; Bangladesh; Belgium; Belize; Benin
Bhutan; Bolivia; Botswana; Brazil; Bulgaria; Burkina Faso; Cambodia; Cameroon; Canada; Chile; China; Colombia
Costa Rica; Croatia; Cuba; Cyprus; Denmark; Ecuador; Egypt; El Salvador; Estonia; Ethiopia; Fiji; Finland; France
Gabon; Germany; Ghana; Greece; Guatemala; Guyana; Honduras; Hungary; Iceland; India; Indonesia; Iran; Iraq; Ireland
Italy; Ivory Coast; Jamaica; Japan; Kazakhstan; Kenya; Kyrgyzstan; Laos; Latvia; Lebanon; Lesotho; Liberia; Libya
Lithuania; Madagascar; Malawi; Malaysia; Mali; Malta; Mauritius; Mexico; Moldova; Mongolia; Montenegro; Morocco
Mozambique; Myanmar; Namibia; Nepal; New Zealand; Nicaragua; Nigeria; North Macedonia; Norway; Oman; Pakistan
Panama; Papua New Guinea; Paraguay; Peru; Poland; Portugal; Qatar; Romania; Rwanda; Samoa; Saudi Arabia; Scotland
Senegal; Serbia; Sierra Leone; Slovakia; Slovenia; Somalia; South Africa; South Korea; Spain; Sri Lanka; Sudan
Suriname; Sweden; Switzerland; Syria; Taiwan; Tajikistan; Tanzania; Thailand; Togo; Tonga; Trinidad and Tobago
Tunisia; Turkey; Turkmenistan; Uganda; Ukraine; Uruguay; Uzbekistan; Vanuatu; Venezuela; Vietnam; Wales; Yemen
Zambia; Zimbabwe
""")

NATIONALITIES = _lines("""
Albanian; Algerian; Angolan; Argentinian; Armenian; Australian; Austrian; Azerbaijani; Bangladeshi; Belgian
Bolivian; Brazilian; Bulgarian; Cambodian; Cameroonian; Canadian; Chilean; Colombian; Costa Rican; Croatian; Cuban
Cypriot; Czech; Danish; Dominican; Ecuadorian; Egyptian; Estonian; Ethiopian; Fijian; Filipino; Finnish; Georgian
Ghanaian; Guatemalan; Haitian; Honduran; Hungarian; Icelandic; Indonesian; Iranian; Iraqi; Israeli; Ivorian
Jamaican; Jordanian; Kazakh; Kenyan; Kuwaiti; Latvian; Lebanese; Liberian; Libyan; Lithuanian; Malagasy; Malawian
Malaysian; Malian; Maltese; Mauritian; Mexican; Moldovan; Mongolian; Moroccan; Mozambican; Namibian; Nepalese
Nicaraguan; Nigerian; Norwegian; Omani; Pakistani; Panamanian; Paraguayan; Peruvian; Qatari; Rwandan; Samoan
Saudi; Senegalese; Serbian; Singaporean; Slovak; Slovenian; Somali; South African; Sri Lankan; Sudanese
Surinamese; Swiss; Syrian; Taiwanese; Tanzanian; Tongan; Trinidadian; Tunisian; Ugandan; Ukrainian; Uruguayan
Uzbek; Venezuelan; Yemeni; Zambian; Zimbabwean
""")

# ----- work and study -------------------------------------------------------------------------------

JOBS = _lines("""
accountant; actuary; acupuncturist; aerospace engineer; air traffic controller; aircraft mechanic; anaesthetist
animator; archaeologist; architect; archivist; art director; art restorer; audiologist; auditor; baker; bank teller
barista; bartender; beekeeper; biochemist; biomedical engineer; blacksmith; boat builder; bookkeeper; botanist
bricklayer; bus driver; butcher; cabinet maker; cardiologist; carpenter; cartographer; chef; chemical engineer
chiropractor; civil engineer; claims adjuster; clinical psychologist; commercial pilot; compliance officer
concert pianist; conservator; copywriter; costume designer; court reporter; crane operator; customs officer
data analyst; data scientist; dental hygienist; dermatologist; dietitian; dispatcher; diving instructor
dog groomer; driving instructor; ecologist; economist; electrician; elevator mechanic; emergency dispatcher
environmental lawyer; epidemiologist; event planner; farrier; fashion buyer; ferry captain; film editor
financial adviser; firefighter; fishmonger; flight attendant; florist; food scientist; forensic accountant
forester; fundraiser; furniture restorer; game designer; gardener; geologist; glassblower; goldsmith
graphic designer; hairdresser; harbour pilot; heating engineer; historian; horticulturist; hotel manager
hydrologist; illustrator; immigration lawyer; industrial designer; insurance broker; interior designer
interpreter; investigative journalist; jeweller; judge; kindergarten teacher; lab technician; landscape architect
librarian; lighthouse keeper; line cook; locksmith; locomotive engineer; luthier; machinist; marine biologist
massage therapist; mathematician; mechanical engineer; meteorologist; midwife; mining engineer; museum curator
music teacher; neurologist; notary; nurse; nurse practitioner; occupational therapist; optician; optometrist
orthodontist; paediatrician; painter and decorator; paralegal; paramedic; park ranger; pastry chef; patent attorney
pathologist; payroll clerk; perfumer; pharmacist; photographer; physiotherapist; piano tuner; plasterer; plumber
podiatrist; police officer; postal worker; potter; primary school teacher; private investigator; probation officer
product manager; project manager; proofreader; property surveyor; prosthetist; psychiatrist; public defender
quantity surveyor; radio producer; radiographer; real estate agent; receptionist; roofer; sailmaker; saxophonist
school counsellor; screenwriter; sculptor; seismologist; set designer; sheep farmer; shipping clerk
sign language interpreter; social worker; software engineer; sommelier; sound engineer; speech therapist
statistician; stonemason; structural engineer; stunt coordinator; subtitler; surveyor; tailor; tax adviser
taxi driver; technical writer; tour guide; toxicologist; train driver; tram driver; translator; travel agent
tree surgeon; truck driver; typesetter; underwriter; upholsterer; urban planner; veterinarian; video editor
violin maker; volcanologist; watchmaker; web developer; wedding photographer; welder; wind turbine technician
winemaker; yoga instructor; zookeeper
""")

# Employers are composed "{head} {tail}". Heads are held out, so every full name is.
COMPANY_HEADS = _lines("""
Aldercroft; Alderwick; Ambergate; Anvilstone; Applewhite; Arrowmere; Ashcombe; Astervale; Baywater; Beaconfield
Birchline; Blackthorn; Blueharbour; Bramwell; Brightwater; Brookhollow; Calderbank; Cedarcrest; Cinderford
Clearwater; Cobaltline; Copperfield; Corriedale; Crestmoor; Dawnridge; Deepwell; Driftwood; Dunmore; Eastgate
Ebonwood; Elderbrook; Emberline; Fairhaven; Falconridge; Farrowdale; Fernhill; Foxglove; Frostwick; Galebrook
Glenmarch; Goldcrest; Granitepeak; Greyfriars; Halcyon; Harrowgate; Hartwell; Havenbrook; Hawksworth; Heathrow Lane
Highmoor; Hollowbrook; Ironbridge; Ivorygate; Juniper Row; Kestrel; Kingsmead; Kittiwake; Lakemont; Langford
Larkspur; Linden Row; Longmeadow; Lowfield; Lumenhurst; Maplestone; Marlowe Hill; Meridian; Merrowdown; Millbrook
Mistral; Moorgate; Mossfield; Nettlebank; Northwind; Oakhaven; Oldcastle; Orchard Lane; Ottermill; Overbrook
Pennywell; Pinecrest; Quarryside; Quillon; Ravenscar; Redfern; Ridgeway; Riverbend; Rookhope; Rosewall
Rushmere; Saltmarsh; Sandpiper; Seacliff; Shearwater; Silverbirch; Skylark; Slatestone; Southbank; Starling
Stonebridge; Summerfield; Sundial; Swiftwater; Tallowmere; Tamarind; Thornbury; Tidewater; Timberline; Underhill
Upland; Valemont; Wainwright; Waterside; Wavecrest; Westbrook; Whinfell; Whitlock; Wildrose; Windrush; Wolfden
Woodmere; Wrenfield; Yarrowby; Yewtree
""")
COMPANY_TAILS = _lines("""
Analytics; Architects; Aviation; Bank; Biotech; Brewing; Capital; Consulting; Dairies; Design; Electric; Energy
Engineering; Foods; Freight; Games; Hotels; Insurance; Labs; Logistics; Media; Motors; Pharma; Publishing
Robotics; Shipping; Software; Studios; Systems; Telecom; Textiles; Ventures
""")

# Schools are composed from a held-out head and a form.
SCHOOL_HEADS = _lines("""
Abbotsley; Addiscombe; Alderney; Ambleside; Arkwright; Ashdown; Barrowfield; Beckford; Bellhaven; Blakemore
Bexcombe; Braeburn; Branksome; Brindley; Burnham; Caldwell; Carrowmore; Chadwick; Charnwood; Claremont
Coldstream; Corbridge; Cranleigh; Dalhurst; Darrowby; Denholm; Dovecote; Dunstan; Easthope; Edgemont; Ellesmere
Elmstead; Fairlight; Farnsworth; Fenwick; Finchley Green; Garrowby; Gilcrest; Glenrothes; Greystoke; Hadleigh
Hallworth; Harcourt; Haverford; Hazelmere; Holloway; Ingleby; Inverleigh; Kelbrook; Kenmore; Kilbride; Kingsbury
Lansdowne; Lathbury; Ledbury; Lockwood; Lynmouth; Marchmont; Marston; Mayfield; Melrose; Montclair; Netherby
Norwood; Oakridge; Ormsby; Pemberton; Penhallow; Priorsfield; Radcliffe; Ravenhill; Rothbury; Rowanmoor; Saxonby
Selwyn; Sherbrooke; Stanmore; Stratton; Sutherby; Thackeray; Thornfield; Tresco; Underwood; Wakefield; Wentworth
Westerleigh; Whitcombe; Wickham; Winterbourne; Woolcott; Wycliffe; Yarborough
""")
SCHOOL_FORMS = ["{h} University", "{h} College", "{h} State University", "{h} Polytechnic", "{h} Technical College",
                "{h} Business School", "{h} Art School", "{h} Community College", "{h} Law School", "{h} Medical School"]

MAJORS = _lines("""
accounting; aerospace engineering; agricultural science; anthropology; applied mathematics; archaeology
architecture; art history; astronomy; astrophysics; biochemistry; biomedical engineering; botany
business administration; chemical engineering; chemistry; civil engineering; classics; cognitive science
comparative literature; computer science; creative writing; criminology; dentistry; development studies
early childhood education; ecology; economics; electrical engineering; English literature; environmental science
fashion design; film studies; fine art; food science; forestry; genetics; geography; geology; graphic design
history; hospitality management; human resources; industrial design; information systems; international relations
journalism; kinesiology; landscape architecture; law; linguistics; marine biology; marketing; materials science
mechanical engineering; media studies; medicine; microbiology; molecular biology; music composition; musicology
neuroscience; nursing; nutrition; oceanography; pharmacy; philosophy; photography; physics; physiotherapy
political science; psychology; public health; public policy; religious studies; social work; sociology
software engineering; statistics; structural engineering; theatre studies; theology; urban planning
veterinary medicine; zoology
""")

LANGUAGES = _lines("""
Afrikaans; Albanian; Amharic; Arabic; Armenian; Azerbaijani; Basque; Bengali; Bosnian; Bulgarian; Burmese
Cantonese; Catalan; Cebuano; Croatian; Czech; Danish; Dutch; Estonian; Farsi; Finnish; French; Galician; Georgian
German; Greek; Gujarati; Haitian Creole; Hausa; Hawaiian; Hebrew; Hindi; Hungarian; Icelandic; Igbo; Indonesian
Irish; Italian; Japanese; Javanese; Kannada; Kazakh; Khmer; Kinyarwanda; Korean; Kurdish; Kyrgyz; Lao; Latvian
Lithuanian; Luxembourgish; Macedonian; Malagasy; Malay; Malayalam; Maltese; Mandarin; Maori; Marathi; Mongolian
Nepali; Norwegian; Oromo; Pashto; Polish; Portuguese; Punjabi; Quechua; Romanian; Russian; Samoan; Scottish Gaelic
Serbian; Shona; Sinhala; Slovak; Slovenian; Somali; Spanish; Swahili; Swedish; Tagalog; Tajik; Tamil; Telugu; Thai
Tibetan; Tigrinya; Tongan; Turkish; Ukrainian; Urdu; Uzbek; Vietnamese; Welsh; Wolof; Xhosa; Yiddish; Yoruba; Zulu
""")

# ----- favourites -------------------------------------------------------------------------------------
# Every value of a pool has the same grammatical shape, because one template must fit them all:
# foods, drinks and hobbies are bare noun phrases ("rock climbing", never "to climb").
# Titles avoid ":", "?" and "!" so a fact stays one sentence.

FOODS = _lines("""
apple strudel; arancini; baba ganoush; baked ziti; baklava; banh mi; beef bourguignon; beef rendang; beef stroganoff
bibimbap; biryani; black bean soup; borscht; bouillabaisse; bratwurst; bread pudding; bruschetta; bulgogi; burritos
butter chicken; cacio e pepe; carnitas; cassoulet; ceviche; chana masala; cheese fondue; chicken adobo
chicken katsu; chicken parmesan; chicken satay; chicken tikka masala; chilaquiles; chili con carne; chow mein
churros; clam chowder; cochinita pibil; congee; coq au vin; cornbread; couscous; crab cakes; creme brulee; croquetas
dal makhani; dan dan noodles; dim sum; dolmades; dumplings; egg fried rice; eggplant parmesan; empanadas; enchiladas
falafel; feijoada; fettuccine alfredo; fish and chips; fish tacos; focaccia; french onion soup; fried plantains
gazpacho; gnocchi with pesto; goulash; green papaya salad; grilled halloumi; gumbo; gyoza; hainanese chicken rice
huevos rancheros; hummus; injera with lentils; jambalaya; japchae; jerk chicken; jollof rice; kimchi stew
lamb kofta; lamb tagine; lasagne; lemon meringue pie; lentil soup; lobster rolls; mac and cheese; mango sticky rice
massaman curry; meatball subs; minestrone; miso ramen; moussaka; mushroom risotto; nasi goreng; okonomiyaki
onion bhaji; osso buco; pad thai; paella; palak paneer; pancakes; pani puri; pasta puttanesca; pastel de nata
patatas bravas; peking duck; pelmeni; pho; pierogi; pork schnitzel; potato latkes; poutine
pulled pork; pumpkin soup; quesadillas; ratatouille; red lentil dal; roast lamb; rogan josh; saag aloo; saltimbocca
samosas; sauerbraten; shakshuka; shawarma; shepherd's pie; shrimp and grits; sopa de lima; souvlaki
spaghetti carbonara; spanakopita; spring rolls; sticky toffee pudding; stuffed peppers; sushi; tabbouleh; tacos al pastor
tamales; tandoori chicken; tempura; teriyaki salmon; tiramisu; tom yum soup; tonkatsu; tortilla espanola; tteokbokki
veal milanese; vegetable tagine; vindaloo; waffles; welsh rarebit; wonton soup; yakitori; yorkshire pudding; zaru soba
""")

COLOURS = _lines("""
amber; apricot; aquamarine; burgundy; burnt orange; canary yellow; cerulean; charcoal; chartreuse; cobalt blue
copper; cornflower blue; cream; crimson; dusty pink; emerald green; forest green; fuchsia; indigo; khaki; lavender
lemon yellow; lilac; lime green; magenta; mahogany; maroon; mauve; midnight blue; mint green; moss green
mustard yellow; navy blue; ochre; olive green; pale grey; peach; periwinkle; pistachio green; plum; powder blue
royal blue; russet; rust; saffron; sage green; salmon pink; sand; scarlet; sea green; sepia; sky blue; slate grey
steel blue; tan; tangerine; taupe; teal; terracotta; turquoise; ultramarine; vermilion; violet; wine red
""")

BANDS = _lines("""
ABBA; AC/DC; Alabama Shakes; Alt-J; Arcade Fire; Arctic Monkeys; Beach House; Belle and Sebastian
Big Thief; Black Pumas; Black Sabbath; Blondie; Blur; Bon Iver; Boygenius; Buena Vista Social Club; Calexico
Camera Obscura; Cigarettes After Sex; Cocteau Twins; Coldplay; Creedence Clearwater Revival; Daft Punk
Death Cab for Cutie; Deep Purple; Depeche Mode; Dire Straits; Dropkick Murphys; Duran Duran; Earth, Wind and Fire
Echo and the Bunnymen; Elbow; Explosions in the Sky; Fleet Foxes; Fleetwood Mac; Foo Fighters; Fontaines DC
Gipsy Kings; Gogol Bordello; Gorillaz; Green Day; Guns N' Roses; Haim; Iron Maiden; Joy Division; Khruangbin
King Crimson; King Gizzard and the Lizard Wizard; Kings of Leon; Kraftwerk; Ladysmith Black Mambazo; LCD Soundsystem
Led Zeppelin; Los Lobos; Mano Negra; Massive Attack; Metallica; Midnight Oil; Modest Mouse; Mogwai; Motorhead
Mumford and Sons; My Bloody Valentine; Neutral Milk Hotel; New Order; Nine Inch Nails; Nirvana; Oasis
Of Monsters and Men; Os Mutantes; Pearl Jam; Pink Floyd; Pixies; Portishead; Public Enemy; Pulp; Queen
Queens of the Stone Age; Radiohead; Rage Against the Machine; Rammstein; Red Hot Chili Peppers; Roxy Music; Rush
Sigur Ros; Simple Minds; Siouxsie and the Banshees; Sleater-Kinney; Slowdive; Snarky Puppy; Sonic Youth; Soundgarden
Steely Dan; Stereolab; Talking Heads; Tame Impala; Tears for Fears; The Beach Boys; The Beatles; The Black Keys
The Chemical Brothers; The Clash; The Cranberries; The Cure; The Doors; The Flaming Lips; The Kinks; The Killers
The National; The Pogues; The Police; The Prodigy; The Ramones; The Rolling Stones; The Smashing Pumpkins
The Smiths; The Specials; The Stone Roses; The Strokes; The Velvet Underground; The War on Drugs; The White Stripes
The Who; The xx; Tinariwen; Toots and the Maytals; Tool; TV on the Radio; U2; Vampire Weekend; Weezer; Wilco
Wolf Alice; Wu-Tang Clan; Yeah Yeah Yeahs; Yo La Tengo; ZZ Top
""")

FILMS = _lines("""
A Separation; Alien; All About My Mother; Amelie; Apocalypse Now; Arrival; Babette's Feast; Back to the Future
Bicycle Thieves; Blade Runner; Breathless; Brief Encounter; Casablanca; Children of Men; Chinatown; Chungking Express
Cinema Paradiso; Citizen Kane; City of God; Close Encounters of the Third Kind; Crouching Tiger, Hidden Dragon
Das Boot; Days of Heaven; Do the Right Thing; Double Indemnity; Drive My Car; Eternal Sunshine of the Spotless Mind
Everything Everywhere All at Once; Fargo; Get Out; Goodfellas; Grave of the Fireflies; Groundhog Day
Howl's Moving Castle; In the Mood for Love; Inception; Jaws; Jurassic Park; Kiki's Delivery Service; La Haine
La La Land; Lawrence of Arabia; Life Is Beautiful; Lost in Translation; Mad Max Fury Road; Memento; Metropolis
Moonlight; Mulholland Drive; My Neighbour Totoro; No Country for Old Men; North by Northwest; Oldboy
On the Waterfront; Once Upon a Time in the West; Pan's Labyrinth; Parasite; Paris, Texas; Persepolis
Portrait of a Lady on Fire; Princess Mononoke; Pulp Fiction; Raging Bull; Raiders of the Lost Ark; Ran; Rashomon
Rear Window; Roma; Roman Holiday; Run Lola Run; Seven Samurai; Shoplifters; Singin' in the Rain; Some Like It Hot
Spirited Away; Stalker; Sunset Boulevard; Taxi Driver; The Apartment; The Battle of Algiers; The Big Lebowski
The Bridge on the River Kwai; The Celebration; The Dark Knight; The Departed; The Godfather; The Grand Budapest Hotel
The Great Escape; The Handmaiden; The Lives of Others; The Lord of the Rings; The Matrix; The Princess Bride
The Seventh Seal; The Shawshank Redemption; The Shining; The Silence of the Lambs; The Social Network; The Sting
The Third Man; The Thing; The Truman Show; The Usual Suspects; The Wages of Fear; The Wizard of Oz; There Will Be Blood
Thelma and Louise; Tokyo Story; Toy Story; Trainspotting; Vertigo; WALL-E; When Harry Met Sally; Whiplash
Wings of Desire; Yojimbo; Your Name
""")

BOOKS = _lines("""
A Brief History of Seven Killings; A Confederacy of Dunces; A Fine Balance; A Gentleman in Moscow
A Hundred Years of Solitude; A Suitable Boy; A Tale for the Time Being; A Wizard of Earthsea; All the Light We Cannot See
Americanah; Beloved; Blood Meridian; Brave New World; Brideshead Revisited; Catch-22; Cloud Atlas; Cold Comfort Farm
Crime and Punishment; Dune; East of Eden; Frankenstein; Giovanni's Room; Gilead; Go Tell It on the Mountain
Great Expectations; Half of a Yellow Sun; Hamnet; Heart of Darkness; Homegoing; Housekeeping; If on a Winter's Night a Traveller
Infinite Jest; Invisible Cities; Invisible Man; Kafka on the Shore; Kindred; Klara and the Sun; Les Miserables
Life of Pi; Lincoln in the Bardo; Lonesome Dove; Love in the Time of Cholera; Middlemarch; Midnight's Children
Moby-Dick; Never Let Me Go; Norwegian Wood; Of Mice and Men; One Flew Over the Cuckoo's Nest; Pachinko
Pale Fire; Parable of the Sower; Persuasion; Piranesi; Pride and Prejudice; Rebecca of Sunnybrook Farm; Season of Migration to the North
Slaughterhouse-Five; Snow Crash; Solaris; Song of Solomon; Station Eleven; Stoner; Swann's Way; The Age of Innocence
The Bell Jar; The Blind Assassin; The Book Thief; The Brothers Karamazov; The Catcher in the Rye; The Color Purple
The Count of Monte Cristo; The Dispossessed; The God of Small Things; The Grapes of Wrath; The Great Gatsby
The Handmaid's Tale; The Hobbit; The House of the Spirits; The Kite Runner; The Left Hand of Darkness
The Master and Margarita; The Name of the Rose; The Old Man and the Sea; The Overstory; The Painted Bird
The Remains of the Day; The Road; The Secret History; The Shadow of the Wind; The Sound and the Fury
The Stranger; The Sun Also Rises; The Three-Body Problem; The Tin Drum; The Unbearable Lightness of Being
The Underground Railroad; The Vegetarian; The Wind-Up Bird Chronicle; Their Eyes Were Watching God; Things Fall Apart
To Kill a Mockingbird; To the Lighthouse; Ulysses; Under the Volcano; War and Peace; Watership Down; White Teeth
Wolf Hall; Wuthering Heights
""")

SPORTS = _lines("""
aikido; alpine skiing; archery; badminton; baseball; basketball; beach volleyball; biathlon; bouldering; bowls
boxing; canoe slalom; cricket; croquet; cross-country skiing; curling; cycling; darts; discus; dressage; fencing
field hockey; figure skating; futsal; Gaelic football; golf; gymnastics; handball; hurling; ice hockey; judo
kabaddi; karate; kickboxing; lacrosse; long jump; netball; orienteering; padel; pickleball; pole vault; polo
powerlifting; racquetball; rowing; rugby league; rugby union; sailing; sepak takraw; shot put; skateboarding
ski jumping; snooker; snowboarding; softball; speed skating; squash; sumo; surfing; synchronised swimming
table tennis; taekwondo; tennis; track cycling; trampolining; triathlon; ultimate frisbee; volleyball; water polo
weightlifting; windsurfing; wrestling
""")

# Football clubs: they take no article ("I support Ajax"), which a mixed pool of teams would not.
TEAMS = _lines("""
AC Milan; Ajax; Al Ahly; Anderlecht; Arsenal; AS Roma; Aston Villa; Atalanta; Athletic Bilbao; Atletico Madrid
Bayer Leverkusen; Bayern Munich; Benfica; Besiktas; Boca Juniors; Borussia Dortmund; Botafogo; Brighton; Celtic
Club America; Club Brugge; Colo-Colo; Corinthians; Cruz Azul; Crystal Palace; Dinamo Zagreb; Dynamo Kyiv
Eintracht Frankfurt; Everton; FC Basel; FC Copenhagen; FC Porto; Fenerbahce; Feyenoord; Fiorentina; Flamengo
Fluminense; Fulham; Galatasaray; Gremio; Hajduk Split; Hearts; Hibernian; Independiente; Inter Milan; Juventus
Kaizer Chiefs; Lazio; Leeds United; Leicester City; Lille; Liverpool FC; Malmo FF; Manchester City; Monaco; Napoli
Newcastle United; Nottingham Forest; Olympiacos; Orlando Pirates; Palmeiras; Panathinaikos; Penarol; PSV Eindhoven
Rangers; Rapid Vienna; RB Leipzig; Real Betis; Real Madrid; Real Sociedad; Red Star Belgrade; River Plate
Rosenborg; Santos; Sevilla; Shakhtar Donetsk; Slavia Prague; Sparta Prague; Sporting Lisbon; Sunderland
Torino; Tottenham; Universidad de Chile; Valencia CF; Villarreal; West Ham; Wolves; Wydad Casablanca; Young Boys
Zamalek; Zenit
""")

DRINKS = _lines("""
apple cider; ayran; barley tea; bubble tea; buttermilk; chai; chamomile tea; cherry cola; chocolate milk; coconut water
cranberry juice; cream soda; dandelion and burdock; elderflower cordial; ginger ale; ginger beer; grapefruit juice
green tea; hibiscus tea; horchata; hot chocolate; iced tea; jasmine tea; kefir; kombucha; lapsang souchong; lassi
lemon barley water; lemonade; limeade; mango lassi; masala chai; mate; mint tea; oat milk; oolong tea
orange juice; passion fruit juice; peppermint tea; pineapple juice; pomegranate juice; root beer; rooibos
salted lassi; sarsaparilla; sparkling water; tamarind juice; tomato juice; tonic water; turmeric milk; yuzu soda
agua de jamaica; almond milk; Assam tea; bitter lemon; black tea with lemon; blackcurrant squash; blood orange juice
carrot juice; chrysanthemum tea; cloudy apple juice; cold barley water; cucumber water; Darjeeling
decaf tea; Earl Grey; egg cream; genmaicha; ginger tea; guava juice; hojicha; honey lemon water; iced matcha
Irn-Bru; kvass; lemon iced tea; lychee juice; malted milk; matcha; milk tea; mulled apple juice; nettle tea
pear juice; pink lemonade; prune juice; rice milk; rose lemonade; sencha; sugarcane juice; sweet tea
Thai iced tea; Turkish tea; Vimto; watermelon juice; white tea; yerba mate; yoghurt soda
""")

CUISINES = _lines("""
Afghan; Argentinian; Basque; Brazilian; Burmese; Cajun; Cantonese; Caribbean; Catalan; Creole; Cuban; Ethiopian
Filipino; Georgian; Greek; Gujarati; Hawaiian; Hungarian; Indonesian; Israeli; Jamaican; Japanese; Keralan; Korean
Lebanese; Malaysian; Mexican; Moroccan; Nepalese; Nigerian; Oaxacan; Pakistani; Persian; Peruvian; Polish
Portuguese; Punjabi; Sardinian; Senegalese; Sichuan; Sicilian; Singaporean; Sri Lankan; Swedish; Syrian; Taiwanese
Thai; Tibetan; Turkish; Tuscan; Ukrainian; Uzbek; Venezuelan; Vietnamese; Yemeni
""")

HOBBIES = _lines("""
amateur astronomy; amateur radio; archery; baking sourdough; beekeeping; birdwatching; blacksmithing; board games
bonsai; bookbinding; bouldering; brewing beer; calligraphy; candle making; canoeing; card magic; chess; cold-water swimming
collecting vinyl records; crochet; crossword puzzles; cross-stitch; cycling; dog agility; drone photography
embroidery; fencing; film photography; fly fishing; foraging; fossil hunting; furniture restoration; gardening
genealogy; geocaching; glass blowing; hiking; home brewing; horse riding; ice skating; indoor climbing; jigsaw puzzles
juggling; kayaking; kite flying; knitting; landscape painting; leatherwork; lino printing; long-distance running
macrame; metal detecting; model railways; model ship building; mountain biking; mushroom foraging; open-water swimming
orienteering; origami; paragliding; pottery; quilting; rock climbing; roller skating; rowing; sailing; salsa dancing
scuba diving; sea kayaking; sewing; sketching; skydiving; snorkelling; soap making; stand-up paddleboarding
stargazing; surfing; swing dancing; tabletop role-playing games; tai chi; tango; trail running; urban sketching
watercolour painting; weaving; whittling; wild camping; wood carving; woodturning; yoga
""")

# Instruments take "the": "I play the cello".
INSTRUMENTS = _lines("""
accordion; alto saxophone; bagpipes; banjo; baritone horn; bass clarinet; bass guitar; bassoon; bodhran; bouzouki
cello; clarinet; classical guitar; concertina; cornet; didgeridoo; double bass; drums; dulcimer; electric guitar
euphonium; fiddle; flugelhorn; flute; French horn; glockenspiel; harmonica; harp; harpsichord; kalimba; koto
lap steel guitar; lute; mandolin; marimba; melodica; oboe; organ; oud; pedal steel guitar; piano; piccolo
recorder; sitar; tabla; tenor saxophone; theremin; tin whistle; trombone; trumpet; tuba; ukulele; upright bass
vibraphone; viola; violin; xylophone; zither
""")

# ----- pets, things, sizes ------------------------------------------------------------------------------

# What kind of pet a person has. Takes an article: "I have a beagle".
PET_SPECIES = _lines("""
African grey parrot; Abyssinian cat; axolotl; basset hound; beagle; bearded dragon; Bengal cat; betta fish
border collie; boxer; budgerigar; Burmese cat; chinchilla; cockapoo; cockatiel; corgi; corn snake; dachshund
dalmatian; Dutch rabbit; ferret; French bulldog; gerbil; golden retriever; goldfish; greyhound; guinea pig
hedgehog; hermit crab; Irish setter; Jack Russell terrier; koi; labradoodle; leopard gecko; lop-eared rabbit
lovebird; Maine Coon; miniature schnauzer; Norwegian forest cat; pug; ragdoll cat; rescue greyhound
Russian blue; Shetland pony; Siamese cat; Siberian husky; springer spaniel; sugar glider; tabby cat; tortoise
tuxedo cat; whippet; Yorkshire terrier; African pygmy hedgehog; angora rabbit; ball python; bantam hen
barn cat; Birman cat; blue-tongued skink; box turtle; British shorthair; calico cat; canary; chameleon
cockatoo; Cornish rex; crested gecko; degu; Devon rex; donkey; fancy rat; fire-bellied toad; Flemish giant rabbit
ginger tomcat; green iguana; Indian ringneck parakeet; miniature donkey; miniature pig; Netherland dwarf rabbit
pygmy goat; racing pigeon; red-eared slider; rescue lurcher; Scottish fold; sphynx cat; stick insect
Syrian hamster; tarantula; three-legged cat; tree frog; zebra finch
""")

# The breed of a pet that is itself the subject: "My dog is a whippet."
BREEDS = _lines("""
Afghan hound; Airedale terrier; Akita; Alaskan malamute; Australian shepherd; Bernese mountain dog; bichon frise
bloodhound; Boston terrier; Brittany spaniel; bull terrier; cairn terrier; cavalier King Charles spaniel; chihuahua
chow chow; cocker spaniel; deerhound; Dobermann; English setter; fox terrier; German shepherd; Great Dane; havanese
Irish wolfhound; keeshond; Labrador; lurcher; Maltese; mastiff; Newfoundland; papillon; pointer; Pomeranian; poodle
Portuguese water dog; Rhodesian ridgeback; rottweiler; Saint Bernard; saluki; samoyed; Scottish terrier; shiba inu
shih tzu; Staffordshire bull terrier; Tibetan terrier; vizsla; weimaraner; West Highland terrier
American bulldog; Anatolian shepherd; Australian cattle dog; basenji; bearded collie; Bedlington terrier
Belgian malinois; Border terrier; borzoi; Bouvier des Flandres; boxer cross; briard; Cardigan corgi
Chesapeake Bay retriever; Chinese crested; clumber spaniel; curly-coated retriever; Dandie Dinmont terrier
English bulldog; Finnish lapphund; flat-coated retriever; German pointer; Glen of Imaal terrier; Gordon setter
harrier; Icelandic sheepdog; Italian greyhound; Japanese spitz; Kerry blue terrier; komondor; kuvasz
Lakeland terrier; leonberger; Lhasa apso; miniature pinscher; Norfolk terrier; Norwegian elkhound
Old English sheepdog; otterhound; Pekingese; pharaoh hound; Pyrenean mountain dog; schipperke; Sealyham terrier
Shetland sheepdog; Skye terrier; Swedish vallhund; Welsh terrier; wire-haired dachshund; xoloitzcuintli
""")

CARS = _lines("""
Alfa Romeo Giulia; Audi A3; Audi Q5; BMW 3 Series; BMW i3; Chevrolet Bolt; Chevrolet Silverado; Citroen C3
Citroen Berlingo; Dacia Duster; Dacia Sandero; Fiat 500; Fiat Panda; Ford Fiesta; Ford Focus; Ford Ranger
Honda Accord; Honda Civic; Honda CR-V; Honda Jazz; Hyundai i20; Hyundai Ioniq; Hyundai Tucson; Jeep Wrangler
Kia Ceed; Kia Niro; Kia Sportage; Land Rover Defender; Lexus RX; Mazda 3; Mazda CX-5; Mazda MX-5
Mercedes A-Class; Mini Cooper; Mitsubishi Outlander; Nissan Leaf; Nissan Micra; Nissan Qashqai; Opel Corsa
Peugeot 208; Peugeot 3008; Polestar 2; Renault Clio; Renault Megane; Renault Zoe; Seat Ibiza; Seat Leon
Skoda Fabia; Skoda Octavia; Subaru Forester; Subaru Outback; Suzuki Jimny; Suzuki Swift; Tesla Model 3
Tesla Model Y; Toyota Camry; Toyota Corolla; Toyota Hilux; Toyota Prius; Toyota RAV4; Toyota Yaris; Vauxhall Astra
Volkswagen Golf; Volkswagen Passat; Volkswagen Polo; Volkswagen Tiguan; Volvo V60; Volvo XC40; Volvo XC90
Alfa Romeo Stelvio; Audi A4; Audi TT; BMW 1 Series; BMW X3; BYD Atto 3; Chevrolet Malibu; Chrysler Pacifica
Cupra Born; Dodge Charger; Fiat Tipo; Ford Bronco; Ford Kuga; Ford Mustang; Ford Puma; Genesis G70; Honda Fit
Honda HR-V; Hyundai Kona; Hyundai Santa Fe; Jaguar XE; Jeep Renegade; Kia Picanto; Kia Soul; Lada Niva
Lexus IS; Mazda 2; Mazda 6; Mercedes C-Class; MG ZS; Mini Countryman; Mitsubishi L200; Nissan Juke
Nissan Navara; Opel Astra; Peugeot 308; Porsche Macan; Renault Captur; Renault Twingo; Saab 900; Seat Arona
Skoda Kodiaq; Skoda Superb; Smart Fortwo; Subaru Impreza; Suzuki Vitara; Toyota Aygo; Toyota Land Cruiser
Vauxhall Corsa; Volkswagen Beetle; Volkswagen Caddy; Volkswagen Transporter; Volvo 240
""")

# After "allergic to".
ALLERGIES = _lines("""
almonds; aspirin; avocado; bananas; bee stings; birch pollen; cashews; cat hair; celery; chlorine; cinnamon
codeine; dog hair; dust mites; eggs; feathers; gluten; grass pollen; hazelnuts; horse hair; ibuprofen; kiwi fruit
lanolin; latex; lupin; mango; mould spores; mustard; nickel; oysters; peanuts; penicillin; pine nuts; pistachios
ragweed; sesame; shellfish; soy; strawberries; sulphites; sunscreen; tree nuts; walnuts; wasp stings; wheat; wool
""")

PHONES = _lines("""
Fairphone 4; Fairphone 5; Google Pixel 6; Google Pixel 7; Google Pixel 8; Honor 90; Huawei P30; Huawei P40; iPhone 11
iPhone 12; iPhone 13; iPhone 14; iPhone 15; iPhone SE; Motorola Edge; Motorola Razr; Nokia 3310; Nokia G21
Nothing Phone 2; OnePlus 9; OnePlus 11; OnePlus Nord; Oppo Find X5; Oppo Reno 8; Realme GT; Samsung Galaxy A54
Samsung Galaxy S21; Samsung Galaxy S22; Samsung Galaxy S23; Samsung Galaxy Z Flip; Sony Xperia 5; Sony Xperia 10
Xiaomi 12; Xiaomi 13; Xiaomi Redmi Note 12; Asus Zenfone 9; Asus ROG Phone 6; BlackBerry Key2; CAT S62; Doro 8100
Google Pixel 4a; Google Pixel 5; Google Pixel Fold; HTC U12; Honor Magic 5; Huawei Mate 50; iPhone 8; iPhone XR
iPhone 12 Mini; iPhone 13 Pro; iPhone 14 Plus; iPhone 15 Pro; LG Velvet; LG Wing; Motorola Moto G7; Motorola One
Nokia 7 Plus; Nokia X30; Nothing Phone 1; OnePlus 7T; OnePlus 10 Pro; Oppo A78; Poco F5; Poco X5; Realme 11 Pro
Samsung Galaxy A14; Samsung Galaxy A34; Samsung Galaxy Note 10; Samsung Galaxy S10; Samsung Galaxy S20 FE
Samsung Galaxy Z Fold; Sony Xperia 1; TCL 30; Vivo V27; Vivo X90; Xiaomi Mi 11; Xiaomi Poco M4; ZTE Axon 40
""")

# Coffee orders are composed: [modifier] [milk] base [extra]. Thousands of strings, held out whole.
COFFEE_BASES = ["latte", "cappuccino", "flat white", "americano", "espresso", "macchiato", "mocha", "cortado",
                "cold brew", "filter coffee", "pour-over", "chai latte", "matcha latte", "long black", "iced coffee"]
COFFEE_MODIFIERS = ["", "", "", "iced", "decaf", "double", "large", "small", "extra-hot", "half-caff"]
COFFEE_MILKS = ["", "", "", "oat milk", "almond milk", "soy milk", "skimmed milk", "coconut milk", "whole milk"]
COFFEE_EXTRAS = ["", "", "", "", "with an extra shot", "with one sugar", "with two sugars", "with caramel syrup",
                 "with vanilla syrup", "with no foam", "with cinnamon on top", "with hazelnut syrup", "with honey"]

PET_TOYS = _lines("""
chewed-up slipper; crinkly tunnel; feather wand; frayed rope; fuzzy mouse; jingly ball; knotted sock
laser pointer; old tennis ball; plush hedgehog; rubber chicken; rubber bone; squeaky carrot; squeaky duck
squeaky pig; stuffed badger; stuffed fox; stuffed lamb; treat puzzle; tug rope; wobbly feeder; yellow frisbee
cardboard box; catnip banana; plush octopus; plastic spring; stuffed squirrel; bouncy stick; battered teddy bear
bell on a string; blue rubber ring; braided fleece tug; chewed cork; crinkle fish; deflated football
dangling pom-pom; empty paper bag; felt carrot; floppy rabbit; giant pine cone; hollow log; knitted sardine
lumpy cushion; mangled flip-flop; orange traffic cone; paper towel tube; plastic bottle cap; plush crocodile
purple dinosaur; ragged blanket; rolled-up sock; rubber hedgehog; rubber snake; shredded newspaper; snuffle mat
squeaky hamburger; squeaky lobster; stuffed giraffe; stuffed penguin; tattered glove; tennis ball on a rope
wicker ball; willow chew stick; wind-up mouse; wooden ladder; woolly mammoth
""")
PET_TREATS = _lines("""
bits of cheese; blueberries; carrot sticks; chicken jerky; dried liver; dried sprats; frozen peas; peanut butter
pumpkin puree; salmon skin; sardines; slices of apple; sweet potato chews; tuna flakes; turkey bites
cubes of cucumber; boiled egg; dried mealworms; freeze-dried shrimp; slivers of ham; dandelion leaves
banana chips; beef tendons; bits of bacon; bits of watermelon; bone broth ice cubes; chunks of melon; cod skins
cooked chicken hearts; crunchy biscuits; dental sticks; dried anchovies; dried banana; dried cranberries
duck necks; fish skin twists; frozen yoghurt drops; green beans; lamb lung; liver cake; millet sprays
oat cookies; pieces of pear; plain popcorn; rabbit ears; raspberries; rice cakes; roast chicken scraps
scrambled egg; shredded carrot; slices of courgette; sprigs of parsley; steamed broccoli; sunflower seeds
venison strips; yak milk chews
""")

WEEKDAYS = ["Mondays", "Tuesdays", "Wednesdays", "Thursdays", "Fridays", "Saturdays", "Sundays"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]
MONTH_DAYS = [31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]

# ----- generated strings --------------------------------------------------------------------------------
# Wifi passwords are built from two of these words plus digits and sometimes a symbol; a share
# use an invented word instead, as names, pet names and company heads do.
PASSWORD_WORDS = """
acorn anchor badger basalt beacon bramble breeze cactus candle canyon cedar cobalt comet copper coral cricket
dahlia dapple ember falcon fennel fjord garnet glacier harbor heron hickory island jasper juniper kestrel lagoon
lantern lichen lotus magnet marble meadow nectar nimbus onyx orchid otter pebble pepper pigeon quartz quiver
raven river saffron sparrow spruce summit thicket thunder timber topaz tundra velvet walnut willow zephyr zinc
""".split()
PASSWORD_SYMBOLS = ["!", "#", "$", "%", "&", "*", "?", "_", "-", "+"]

# Syllables for invented words ("Zorvik", "Melquanta"): pronounceable, and in no vocabulary.
INVENT_ONSETS = ["b", "br", "d", "dr", "f", "fl", "g", "gl", "gr", "h", "j", "k", "kl", "kr", "l", "m", "n", "p",
                 "pl", "pr", "qu", "r", "s", "sk", "sl", "st", "t", "th", "tr", "v", "vr", "w", "y", "z", "zh"]
INVENT_NUCLEI = ["a", "e", "i", "o", "u", "a", "e", "i", "o", "u", "ai", "au", "ea", "ei", "ia", "io", "ou", "ua"]
# A word is inner syllables (onset + nucleus + sometimes a light coda) then onset + ending.
# Inner codas are single sonorants and endings start with a vowel, so no cluster ever forms
# that an English speaker cannot say: "Zor-v-ik", "Mel-quan-t-a".
INVENT_CODAS = ["r", "l", "n", "m", "s"]
INVENT_ENDINGS = ["a", "ik", "or", "an", "ex", "is", "um", "o", "el", "yn", "ov", "us", "ia", "ara", "ix", "eth",
                  "ar", "en", "io", "ika", "ono", "ux", "ith", "and", "ark", "ost"]

# ----- attributes and their templates ---------------------------------------------------------------------
# Per attribute: "pool" (a key of ToldWorld's pools), "who" (which subjects can have it:
# "person", "relation" for an unnamed relation only, "pet"), "answers" (acceptable forms of the
# gold answer, the first canonical), and "statements" / "questions" / "updates" (templates).
# An attribute without "updates" can still be corrected through CORRECTIONS.

ATTRIBUTES: dict[str, dict] = {}

ATTRIBUTES["city"] = {
    "pool": "cities", "who": "person", "answers": ["{v}", "in {v}"],
    "statements": [
        "{S} [live|lives] in {v}.",
        "[I've|{S} has] been living in {v} for a while now.",
        "[We|{S}] moved to {v} last spring.",
        "[{V} is home these days.|{V} is home for {o} these days.]",
        "{S} [am|is] based in {v}.",
        "{P} apartment is in {v}.",
        "These days {s} [call|calls] {v} home.",
        "{S} [have|has] a place in {v} and [live|lives] there full time.",
        "[I'm|{S} is] currently living in {v}.",
        "The city {s} [live|lives] in is {v}.",
        "{P} home address is in {v}.",
    ],
    "questions": [
        "Where [do|does] {s} live?",
        "Which city [am|is] {s} based in?",
        "Remind me where [I'm|{s} is] living?",
        "What city [do|does] {s} live in?",
        "Where is {p} home these days?",
        "Do you remember where {s} [live|lives]?",
        "In which city [do|does] {s} currently live?",
        "Where [am|is] {s} living at the moment?",
        "Which city [do|does] {s} call home?",
        "Tell me the city {s} [live|lives] in.",
    ],
    "updates": [
        "Actually, {s} moved to {v}.",
        "{S} just relocated to {v}.",
        "{S} [don't|doesn't] live there anymore; it's {v} now.",
        "Big change: {s} [live|lives] in {v} now.",
        "{S} left the old place and settled in {v}.",
        "Update on where {s} [live|lives]: it's {v} now.",
    ],
}

ATTRIBUTES["hometown"] = {
    "pool": "cities", "who": "person", "answers": ["{v}", "in {v}", "from {v}"],
    "statements": [
        "{S} grew up in {v}.",
        "{S} was born and raised in {v}.",
        "{V} is where {s} grew up.",
        "{P} hometown is {v}.",
        "[I'm|{S} is] originally from {v}.",
        "{S} spent {my} whole childhood in {v}.",
        "Growing up, {s} lived in {v}.",
        "{P} childhood home was in {v}.",
        "{S} [come|comes] from {v} originally.",
        "As a kid {s} lived in {v}.",
    ],
    "questions": [
        "Where did {s} grow up?",
        "What is {p} hometown?",
        "Where [am|is] {s} originally from?",
        "Which city was {s} raised in?",
        "Where was {p} childhood home?",
        "Do you remember where {s} grew up?",
        "Where did {s} spend {my} childhood?",
        "What city [do|does] {s} come from originally?",
        "Remind me of {p} hometown.",
        "In which city was {s} born and raised?",
    ],
}

ATTRIBUTES["country_visited"] = {
    "pool": "countries", "who": "person", "answers": ["{v}", "to {v}", "in {v}"],
    "statements": [
        "{S} just got back from a trip to {v}.",
        "{P} most recent trip abroad was to {v}.",
        "The last country {s} visited was {v}.",
        "{S} spent {my} last holiday in {v}.",
        "{S} went to {v} on {my} last holiday.",
        "For {my} last vacation {s} travelled to {v}.",
        "{S} recently came home from travelling around {v}.",
        "{V} was the last place {s} went on holiday.",
        "{P} latest trip overseas took {oo} to {v}.",
    ],
    "questions": [
        "Which country did {s} visit most recently?",
        "Where did {s} go on {my} last holiday?",
        "What was the last country {s} travelled to?",
        "Where was {p} most recent trip abroad?",
        "Which country did {s} just get back from?",
        "Do you remember where {s} last went on vacation?",
        "Where did {p} latest trip overseas take {oo}?",
        "Remind me which country {s} visited last.",
        "What country did {s} spend {my} last holiday in?",
    ],
    "updates": [
        "{S} [have|has] been away again since then, this time to {v}.",
        "Actually, {p} latest trip was to {v}.",
        "Since then {s} took another trip, to {v}.",
        "New stamp in the passport: {s} just came back from {v}.",
        "{S} travelled again after that and visited {v}.",
    ],
}

ATTRIBUTES["nationality"] = {
    "pool": "nationalities", "who": "person", "answers": ["{v}"],
    "statements": [
        "[I'm|{S} is] {v}.",
        "{S} [hold|holds] {a} {v} passport.",
        "{P} nationality is {v}.",
        "{S} [am|is] {a} {v} citizen.",
        "{P} passport is {v}.",
        "By nationality {s} [am|is] {v}.",
        "{S} [have|has] {v} citizenship.",
        "{S} [travel|travels] on {a} {v} passport.",
        "Legally speaking, {s} [am|is] {a} {v} national.",
    ],
    "questions": [
        "What is {p} nationality?",
        "What passport [do|does] {s} hold?",
        "What citizenship [do|does] {s} have?",
        "What nationality [am|is] {s}?",
        "Remind me of {p} nationality.",
        "What kind of passport [do|does] {s} travel on?",
        "Do you remember {p} citizenship?",
        "Which passport [do|does] {s} carry?",
    ],
}

ATTRIBUTES["job"] = {
    "pool": "jobs", "who": "person", "answers": ["{v}", "{a} {v}"],
    "statements": [
        "{S} [work|works] as {a} {v}.",
        "[I'm|{S} is] {a} {v}.",
        "{S} [earn|earns] a living as {a} {v}.",
        "{P} job title is {v}.",
        "By profession, {s} [am|is] {a} {v}.",
        "{S} trained as {a} {v} and still [work|works] as one.",
        "For work, {s} [am|is] {a} {v}.",
        "{P} day job is being {a} {v}.",
        "{S} [have|has] been working as {a} {v} for years.",
        "Professionally, {s} [am|is] {a} {v}.",
    ],
    "questions": [
        "What [do|does] {s} do for a living?",
        "What is {p} job?",
        "What [do|does] {s} work as?",
        "What's {p} profession?",
        "Remind me what {s} [do|does] for work?",
        "Do you know what {p} occupation is?",
        "How [do|does] {s} earn a living?",
        "What is {p} job title?",
        "Tell me what {s} [do|does] professionally.",
    ],
    "updates": [
        "{S} changed careers and [am|is] now {a} {v}.",
        "Actually, {s} retrained, and now [work|works] as {a} {v}.",
        "New job: {s} [am|is] {a} {v} now.",
        "{S} quit that and became {a} {v}.",
        "These days {s} [work|works] as {a} {v} instead.",
    ],
}

ATTRIBUTES["employer"] = {
    "pool": "companies", "who": "person", "answers": ["{v}", "at {v}", "for {v}"],
    "statements": [
        "{S} [work|works] at {v}.",
        "{S} [work|works] for {v}.",
        "{P} employer is {v}.",
        "[I've|{S} has] been with {v} for a few years.",
        "{S} [am|is] on the payroll at {v}.",
        "{V} is the company {s} [work|works] for.",
        "{S} got hired by {v}.",
        "{S} [have|has] a job at {v}.",
        "{V} is where {s} [work|works].",
        "{S} joined {v} a while back and [am|is] still there.",
    ],
    "questions": [
        "Where [do|does] {s} work?",
        "Who [do|does] {s} work for?",
        "What company [do|does] {s} work at?",
        "Who is {p} employer?",
        "Which company employs {o}?",
        "Remind me where {s} [work|works]?",
        "What's the name of the company {s} [work|works] for?",
        "Do you remember {p} employer?",
        "Which firm [am|is] {s} with?",
    ],
    "updates": [
        "{S} switched jobs and [am|is] at {v} now.",
        "Actually, {s} left and joined {v}.",
        "{S} just started at {v}.",
        "New employer for {o}: {v}.",
        "{S} got a better offer and went over to {v}.",
    ],
}

ATTRIBUTES["school"] = {
    "pool": "schools", "who": "person", "answers": ["{v}", "at {v}", "from {v}"],
    "statements": [
        "{S} studied at {v}.",
        "{S} went to {v}.",
        "{S} graduated from {v}.",
        "{P} degree is from {v}.",
        "{S} did {my} studies at {v}.",
        "{V} is where {s} studied.",
        "[I'm|{S} is] a graduate of {v}.",
        "{S} spent {my} student years at {v}.",
        "{P} alma mater is {v}.",
        "{S} got {my} degree at {v}.",
    ],
    "questions": [
        "Where did {s} study?",
        "Which school did {s} go to?",
        "Where did {s} graduate from?",
        "What is {p} alma mater?",
        "Where is {p} degree from?",
        "Remind me where {s} went to school?",
        "Which institution did {s} attend?",
        "Do you remember where {s} got {my} degree?",
        "Where did {s} spend {my} student years?",
    ],
}

ATTRIBUTES["major"] = {
    "pool": "majors", "who": "person", "answers": ["{v}"],
    "statements": [
        "{S} majored in {v}.",
        "{S} studied {v} at university.",
        "{P} degree is in {v}.",
        "{S} [have|has] a degree in {v}.",
        "At university {s} read {v}.",
        "{V} was {p} subject at university.",
        "{S} did {my} degree in {v}.",
        "{P} field of study was {v}.",
        "{S} graduated with a degree in {v}.",
    ],
    "questions": [
        "What did {s} major in?",
        "What did {s} study at university?",
        "What is {p} degree in?",
        "What was {p} field of study?",
        "Which subject did {s} take {my} degree in?",
        "Remind me what {s} studied?",
        "Do you know what {p} major was?",
        "What subject did {s} graduate in?",
    ],
}

ATTRIBUTES["language"] = {
    "pool": "languages", "who": "person", "answers": ["{v}"],
    "statements": [
        "{S} [speak|speaks] {v}.",
        "[I'm|{S} is] fluent in {v}.",
        "{S} can hold a conversation in {v}.",
        "{V} is a language {s} [speak|speaks] well.",
        "{S} [speak|speaks] fluent {v}.",
        "Besides English, {s} [speak|speaks] {v}.",
        "{S} learned {v} and still [use|uses] it a lot.",
        "{P} second language is {v}.",
        "Apart from English, the language {s} [know|knows] is {v}.",
    ],
    "questions": [
        "Which language [do|does] {s} speak besides English?",
        "What language [am|is] {s} fluent in?",
        "What is {p} second language?",
        "Which other language can {s} speak?",
        "Remind me what language {s} [speak|speaks]?",
        "Apart from English, what [do|does] {s} speak?",
        "Do you remember which language {s} [know|knows]?",
        "In which language can {s} hold a conversation?",
    ],
}

ATTRIBUTES["fav_food"] = {
    "pool": "foods", "who": "person", "answers": ["{v}"],
    "statements": [
        "{P} favourite food is {v}.",
        "{S} could eat {v} every single day.",
        "Nothing beats {v} for {o}.",
        "If {s} had to pick one dish, it would be {v}.",
        "{S} [love|loves] {v} more than any other food.",
        "{V}: that's {p} all-time favourite dish.",
        "{P} favorite thing to eat is {v}.",
        "When it comes to food, {p} number one is {v}.",
        "The dish {s} [like|likes] best is {v}.",
        "{S} always [call|calls] {v} the best food there is.",
    ],
    "questions": [
        "What is {p} favourite food?",
        "What's {p} favorite thing to eat?",
        "Which dish [do|does] {s} like best?",
        "What food [do|does] {s} love the most?",
        "Remind me what {p} favourite dish is?",
        "If {s} could only eat one dish, what would it be?",
        "Do you remember {p} favourite food?",
        "What's {p} number one food?",
        "Which food could {s} eat every day?",
    ],
    "updates": [
        "{P} tastes changed; now {my} favourite food is {v}.",
        "Actually, {s} now [prefer|prefers] {v} over everything else.",
        "{S} [have|has] a new favourite dish: {v}.",
        "Lately {p} favourite food has become {v}.",
        "Forget what I said before, {p} favourite food is {v} now.",
    ],
}

ATTRIBUTES["fav_colour"] = {
    "pool": "colours", "who": "person", "answers": ["{v}"],
    "statements": [
        "{P} favourite colour is {v}.",
        "{S} [like|likes] {v} more than any other colour.",
        "{P} favorite color is {v}.",
        "{V} is the colour {s} [like|likes] best.",
        "If {s} [have|has] to choose a colour, it's always {v}.",
        "{S} [pick|picks] {v} whenever there's a choice of colours.",
        "The colour {s} [love|loves] most is {v}.",
        "When it comes to colours, {s} [go|goes] for {v} every time.",
        "{S} [am|is] obsessed with the colour {v}.",
    ],
    "questions": [
        "What is {p} favourite colour?",
        "Which colour [do|does] {s} like best?",
        "What's {p} favorite color?",
        "What colour [do|does] {s} love most?",
        "Remind me of {p} favourite colour.",
        "Which colour [do|does] {s} always go for?",
        "Do you remember what colour {s} [like|likes] most?",
        "What colour would {s} pick if given a choice?",
    ],
    "updates": [
        "{S} changed {my} mind: {my} favourite colour is {v} now.",
        "Actually, {s} [prefer|prefers] {v} these days.",
        "{P} new favourite colour is {v}.",
        "Lately {s} [have|has] been all about {v}.",
    ],
}

ATTRIBUTES["fav_band"] = {
    "pool": "bands", "who": "person", "answers": ["{v}"],
    "statements": [
        "{P} favourite band is {v}.",
        "{S} [call|calls] {v} the best band ever.",
        "{P} all-time favourite band: {v}.",
        "No band means more to {o} than {v}.",
        "{P} favorite band has to be {v}.",
        "The band {s} [love|loves] most is {v}.",
        "{S} [am|is] a huge fan of {v}, more than any other band.",
        "If {s} could only listen to one band, it would be {v}.",
        "{P} number one band is {v}.",
    ],
    "questions": [
        "What is {p} favourite band?",
        "Which band [do|does] {s} love most?",
        "Who is {p} favorite band?",
        "Which band [am|is] {s} the biggest fan of?",
        "Remind me of {p} favourite band.",
        "What band would {s} pick above all others?",
        "Do you remember {p} number one band?",
        "Which band means the most to {o}?",
    ],
    "updates": [
        "{P} favourite band is {v} now.",
        "Actually, {s} [have|has] a new favourite band: {v}.",
        "{S} used to say otherwise, but {my} favourite band these days is {v}.",
        "These days {s} [rate|rates] {v} above every other band.",
    ],
}

ATTRIBUTES["fav_film"] = {
    "pool": "films", "who": "person", "answers": ["{v}"],
    "statements": [
        "{P} favourite film is {v}.",
        "{P} favorite movie is {v}.",
        "{S} [think|thinks] {v} is the greatest film ever made.",
        "{V} is {p} all-time favourite film.",
        "No film comes close to {v} for {o}.",
        "The movie {s} [love|loves] above all others is {v}.",
        "If {s} could only rewatch one film forever, it would be {v}.",
        "{S} always [name|names] {v} as {my} favourite movie.",
        "{P} number one film of all time is {v}.",
    ],
    "questions": [
        "What is {p} favourite film?",
        "What's {p} favorite movie?",
        "Which film [do|does] {s} love above all others?",
        "What movie [do|does] {s} consider the greatest ever?",
        "Remind me of {p} favourite movie.",
        "Which film would {s} rewatch forever?",
        "Do you remember {p} all-time favourite film?",
        "What is {p} number one film?",
    ],
    "updates": [
        "{P} favourite film is {v} now.",
        "Actually, {s} [have|has] a new favourite movie: {v}.",
        "{S} rewatched a lot of films lately, and {my} favourite is now {v}.",
        "These days {s} [put|puts] {v} above every other film.",
    ],
}

ATTRIBUTES["fav_book"] = {
    "pool": "books", "who": "person", "answers": ["{v}"],
    "statements": [
        "{P} favourite book is {v}.",
        "{P} favorite novel is {v}.",
        "{S} [think|thinks] {v} is the best book ever written.",
        "{V} is {p} all-time favourite book.",
        "No book has stayed with {o} like {v}.",
        "The book {s} [love|loves] most is {v}.",
        "If {s} could keep only one book, it would be {v}.",
        "{S} always [recommend|recommends] {v} as {my} favourite book.",
        "{P} number one read of all time is {v}.",
    ],
    "questions": [
        "What is {p} favourite book?",
        "What's {p} favorite novel?",
        "Which book [do|does] {s} love most?",
        "What book [do|does] {s} think is the best ever written?",
        "Remind me of {p} favourite book.",
        "Which book would {s} keep if only one were allowed?",
        "Do you remember {p} all-time favourite book?",
        "What is {p} number one read?",
    ],
    "updates": [
        "{P} favourite book is {v} now.",
        "Actually, {s} [have|has] a new favourite book: {v}.",
        "{S} just finished {v}, and it's {my} new favourite book.",
        "These days {s} [rank|ranks] {v} above every other book.",
    ],
}

ATTRIBUTES["fav_sport"] = {
    "pool": "sports", "who": "person", "answers": ["{v}"],
    "statements": [
        "{P} favourite sport is {v}.",
        "{S} [love|loves] {v} more than any other sport.",
        "{V} is the sport {s} [care|cares] about most.",
        "{P} favorite sport to follow is {v}.",
        "When it comes to sport, nothing beats {v} for {o}.",
        "The sport {s} [like|likes] best is {v}.",
        "{S} [am|is] mad about {v}, more than any other sport.",
        "If {s} could only watch one sport, it would be {v}.",
        "{P} number one sport is {v}.",
    ],
    "questions": [
        "What is {p} favourite sport?",
        "Which sport [do|does] {s} love most?",
        "What's {p} favorite sport to follow?",
        "Which sport [do|does] {s} care about most?",
        "Remind me of {p} favourite sport.",
        "What sport would {s} pick above all others?",
        "Do you remember {p} number one sport?",
        "Which sport [am|is] {s} mad about?",
    ],
    "updates": [
        "{P} favourite sport is {v} now.",
        "Actually, {s} got into {v}, and it's {my} favourite sport these days.",
        "{S} [have|has] a new favourite sport: {v}.",
        "Lately {s} [prefer|prefers] {v} to every other sport.",
    ],
}

ATTRIBUTES["team"] = {
    "pool": "teams", "who": "person", "answers": ["{v}"],
    "statements": [
        "{S} [support|supports] {v}.",
        "[I'm|{S} is] a lifelong {v} fan.",
        "{P} football club is {v}.",
        "{S} [have|has] followed {v} for as long as anyone can remember.",
        "{V}: that's the club {s} [support|supports].",
        "{S} never [miss|misses] a {v} match.",
        "The team {s} [cheer|cheers] for is {v}.",
        "{P} heart belongs to {v} when it comes to football.",
        "{S} [have|has] a season ticket at {v}.",
    ],
    "questions": [
        "Which football club [do|does] {s} support?",
        "What team [am|is] {s} a fan of?",
        "Who [do|does] {s} support?",
        "Which club [do|does] {s} follow?",
        "Remind me which team {s} [cheer|cheers] for?",
        "What is {p} football club?",
        "Do you remember which club {s} [support|supports]?",
        "Which club's matches [do|does] {s} follow?",
    ],
}

ATTRIBUTES["fav_drink"] = {
    "pool": "drinks", "who": "person", "answers": ["{v}"],
    "statements": [
        "{P} favourite drink is {v}.",
        "{S} [drink|drinks] {v} more than anything else.",
        "{V} is {p} go-to drink.",
        "{P} favorite thing to drink is {v}.",
        "Given the choice, {s} always [order|orders] {v}.",
        "The drink {s} [like|likes] best is {v}.",
        "Nothing is as refreshing as {v} for {o}.",
        "If there's {v} on the menu, that's what {s} [get|gets].",
        "{P} drink of choice is {v}.",
    ],
    "questions": [
        "What is {p} favourite drink?",
        "What [do|does] {s} like to drink most?",
        "What's {p} go-to drink?",
        "Which drink [do|does] {s} always order?",
        "Remind me of {p} favourite drink.",
        "What is {p} drink of choice?",
        "Do you remember what {s} [like|likes] to drink best?",
        "What's {p} favorite thing to drink?",
    ],
    "updates": [
        "{P} favourite drink is {v} now.",
        "Actually, {s} switched to {v} as {my} favourite drink.",
        "{S} [have|has] a new go-to drink: {v}.",
        "Lately {s} [prefer|prefers] {v} to anything else.",
    ],
}

ATTRIBUTES["coffee_order"] = {
    "pool": "coffees", "who": "person", "answers": ["{v}", "{a} {v}"],
    "statements": [
        "{P} usual coffee order is {a} {v}.",
        "At the cafe {s} always [get|gets] {a} {v}.",
        "{S} [order|orders] {a} {v} every morning.",
        "{P} coffee order never changes: {a} {v}.",
        "When someone does a coffee run, {s} [ask|asks] for {a} {v}.",
        "{P} regular order at the coffee shop is {a} {v}.",
        "{S} [take|takes] {my} coffee as {a} {v}.",
        "If you're getting coffee for {o}, it's {a} {v}.",
        "The barista knows {p} order by heart: {a} {v}.",
    ],
    "questions": [
        "What is {p} usual coffee order?",
        "What [do|does] {s} order at the cafe?",
        "How [do|does] {s} take {my} coffee?",
        "What coffee [do|does] {s} get every morning?",
        "Remind me of {p} coffee order.",
        "On a coffee run, what [do|does] {s} ask for?",
        "Do you remember {p} regular order at the coffee shop?",
        "What's {p} go-to coffee?",
    ],
    "updates": [
        "{S} changed {my} coffee order to {a} {v}.",
        "Actually, {s} [order|orders] {a} {v} these days.",
        "New coffee order for {o}: {a} {v}.",
        "{S} gave up the old order and now [get|gets] {a} {v}.",
    ],
}

ATTRIBUTES["cuisine"] = {
    "pool": "cuisines", "who": "person", "answers": ["{v}", "{v} food", "{v} cuisine"],
    "statements": [
        "{P} favourite cuisine is {v}.",
        "{S} [love|loves] {v} food more than any other kind.",
        "When eating out, {s} always [choose|chooses] {v} food.",
        "{V} food is what {s} [crave|craves] most.",
        "{P} favorite kind of restaurant is {v}.",
        "Of all the cuisines, {s} [like|likes] {v} best.",
        "If {s} [get|gets] to pick the restaurant, it's going to be {v}.",
        "{S} could eat {v} food all week.",
        "Nothing compares to {v} cooking for {o}.",
    ],
    "questions": [
        "What is {p} favourite cuisine?",
        "What kind of food [do|does] {s} love most?",
        "Which cuisine [do|does] {s} always choose when eating out?",
        "What's {p} favorite kind of restaurant?",
        "Remind me which cuisine {s} [like|likes] best?",
        "What sort of restaurant would {s} pick?",
        "Do you remember {p} favourite cuisine?",
        "Which cuisine [do|does] {s} crave most?",
    ],
}

ATTRIBUTES["hobby"] = {
    "pool": "hobbies", "who": "person", "answers": ["{v}"],
    "statements": [
        "[I'm|{S} is] really into {v}.",
        "{P} main hobby is {v}.",
        "{S} took up {v} a while ago and never stopped.",
        "Most of {p} free time goes on {v}.",
        "{S} [unwind|unwinds] with {v}.",
        "Most weekends {s} [spend|spends] on {v}.",
        "{P} favourite pastime is {v}.",
        "Outside of work, {p} thing is {v}.",
        "{S} [have|has] been hooked on {v} for years.",
    ],
    "questions": [
        "What is {p} main hobby?",
        "What [do|does] {s} do in {my} free time?",
        "What [am|is] {s} really into?",
        "How [do|does] {s} unwind?",
        "Remind me of {p} hobby.",
        "What is {p} favourite pastime?",
        "Do you remember what {s} [do|does] outside of work?",
        "What [do|does] {s} spend most weekends on?",
    ],
    "updates": [
        "{S} dropped that and took up {v} instead.",
        "Actually, {p} main hobby is {v} now.",
        "{S} [have|has] a new hobby: {v}.",
        "These days {s} [spend|spends] all {my} spare time on {v}.",
    ],
}

ATTRIBUTES["instrument"] = {
    "pool": "instruments", "who": "person", "answers": ["{v}", "the {v}"],
    "statements": [
        "{S} [play|plays] the {v}.",
        "[I've|{S} has] been learning the {v}.",
        "{P} instrument is the {v}.",
        "{S} [practise|practises] the {v} most evenings.",
        "The instrument {s} [play|plays] is the {v}.",
        "{S} [take|takes] {v} lessons every week.",
        "{S} [am|is] in a band, playing the {v}.",
        "Musically, {p} thing is the {v}.",
        "{S} picked up the {v} years ago and still [play|plays] it.",
    ],
    "questions": [
        "Which instrument [do|does] {s} play?",
        "What instrument [am|is] {s} learning?",
        "What is {p} instrument?",
        "What [do|does] {s} play when making music?",
        "Remind me what instrument {s} [play|plays]?",
        "{P} instrument, which one is it?",
        "Do you remember which instrument {s} [practise|practises]?",
        "Which instrument did {s} pick up?",
    ],
}

# {x} is the species word and {ax} its article: "I have a dog named Rex."
ATTRIBUTES["pet_name"] = {
    "pool": "pet_names", "who": "person", "aux": "pet_kinds", "answers": ["{v}"],
    "statements": [
        "{S} [have|has] {ax} {x} named {v}.",
        "{P} {x} is called {v}.",
        "{P} {x}'s name is {v}.",
        "{S} named {my} {x} {v}.",
        "{V} is the name of {p} {x}.",
        "{S} adopted {ax} {x} and called it {v}.",
        "{S} [share|shares] the house with {ax} {x} called {v}.",
        "{P} {x} answers to the name {v}.",
        "{S} [have|has] {ax} {x} who goes by {v}.",
    ],
    "questions": [
        "What is {p} {x} called?",
        "What's the name of {p} {x}?",
        "What did {s} name {my} {x}?",
        "What is {p} {x}'s name?",
        "Remind me what {p} {x} is called?",
        "Do you remember the name of {p} {x}?",
        "What name does {p} {x} answer to?",
        "{P} {x} goes by what name?",
    ],
}

ATTRIBUTES["pet_species"] = {
    "pool": "pet_species", "who": "person", "answers": ["{v}", "{a} {v}"],
    "statements": [
        "{S} [have|has] {a} {v}.",
        "{P} pet is {a} {v}.",
        "{S} just adopted {a} {v}.",
        "{S} [own|owns] {a} {v}.",
        "The pet at {p} place is {a} {v}.",
        "{S} [keep|keeps] {a} {v} as a pet.",
        "{S} [look|looks] after {a} {v} at home.",
        "{P} household includes {a} {v}.",
        "[I'm|{S} is] the proud owner of {a} {v}.",
    ],
    "questions": [
        "What kind of pet [do|does] {s} have?",
        "What is {p} pet?",
        "What animal [do|does] {s} keep at home?",
        "Which pet [do|does] {s} own?",
        "Remind me what pet {s} [have|has]?",
        "Do you remember what kind of animal {p} pet is?",
        "What sort of animal [do|does] {s} look after?",
        "What pet lives at {p} place?",
    ],
}

ATTRIBUTES["car"] = {
    "pool": "cars", "who": "person", "answers": ["{v}", "{a} {v}"],
    "statements": [
        "{S} [drive|drives] {a} {v}.",
        "{P} car is {a} {v}.",
        "{S} got {a} {v} last year.",
        "{S} [own|owns] {a} {v}.",
        "The car {s} [drive|drives] is {a} {v}.",
        "Parked outside {p} place is {my} {v}.",
        "{S} [get|gets] around in {a} {v}.",
        "{P} daily driver is {a} {v}.",
        "[I've|{S} has] had {my} {v} for ages.",
    ],
    "questions": [
        "What car [do|does] {s} drive?",
        "What is {p} car?",
        "Which car [do|does] {s} own?",
        "What [do|does] {s} get around in?",
        "Remind me what {s} [drive|drives]?",
        "What make and model is {p} car?",
        "Do you remember {p} car?",
        "What's {p} daily driver?",
    ],
    "updates": [
        "{S} sold the old car and bought {a} {v}.",
        "Actually, {s} [drive|drives] {a} {v} now.",
        "{S} traded it in for {a} {v}.",
        "New car for {o}: {a} {v}.",
    ],
}

ATTRIBUTES["allergy"] = {
    "pool": "allergies", "who": "person", "answers": ["{v}", "to {v}"],
    "statements": [
        "[I'm|{S} is] allergic to {v}.",
        "{S} [have|has] an allergy to {v}.",
        "{P} allergy is to {v}.",
        "{S} can't be around {v} because of an allergy.",
        "{V} will set off {p} allergies.",
        "{S} [react|reacts] badly to {v}; it's an allergy.",
        "Doctors confirmed {s} [am|is] allergic to {v}.",
        "Keep {v} away from {o}: allergy.",
        "The thing {s} [am|is] allergic to is {v}.",
    ],
    "questions": [
        "What [am|is] {s} allergic to?",
        "What is {p} allergy?",
        "What [do|does] {s} have an allergy to?",
        "What sets off {p} allergies?",
        "Remind me what {s} [am|is] allergic to?",
        "What should be kept away from {o} because of an allergy?",
        "Do you remember {p} allergy?",
        "What [do|does] {s} react badly to?",
    ],
}

ATTRIBUTES["birthday"] = {
    "pool": "birthdays", "who": "any", "answers": ["{v}", "on {v}"],
    "statements": [
        "{P} birthday is {v}.",
        "{P} birthday is on {v}.",
        "{S} was born on {v}.",
        "{S} [celebrate|celebrates] {my} birthday on {v}.",
        "{V} is {p} birthday.",
        "Every year on {v}, {s} [turn|turns] a year older.",
        "{P} birthday falls on {v}.",
        "Mark the calendar: {p} birthday is {v}.",
        "{S} [have|has] a birthday every {v}.",
    ],
    "questions": [
        "When is {p} birthday?",
        "What date is {p} birthday?",
        "On what day [do|does] {s} celebrate {my} birthday?",
        "What day does {p} birthday fall on?",
        "Remind me when {p} birthday is?",
        "Do you remember {p} birthday?",
        "When [do|does] {s} turn a year older?",
        "Which date should I mark for {p} birthday?",
    ],
}

# "monotonic": a changed age is a larger one.
ATTRIBUTES["age"] = {
    "pool": "ages", "who": "any", "answers": ["{v}", "{v} years old"], "monotonic": True,
    "statements": [
        "[I'm|{S} is] {v} years old.",
        "{S} just turned {v}.",
        "{P} age is {v}.",
        "{S} [am|is] {v}.",
        "{S} turned {v} on {my} last birthday.",
        "At {v}, {s} [feel|feels] great.",
        "Age-wise, {s} [am|is] {v}.",
        "{S} [am|is] {v} years of age.",
        "{P} last birthday was number {v}.",
    ],
    "questions": [
        "How old [am|is] {s}?",
        "What is {p} age?",
        "What age [am|is] {s}?",
        "How many years old [am|is] {s}?",
        "Remind me how old {s} [am|is]?",
        "Do you remember {p} age?",
        "What age did {s} turn on {my} last birthday?",
        "{P} age, what is it?",
    ],
    "updates": [
        "{S} just had a birthday and [am|is] {v} now.",
        "Actually, {s} [am|is] {v} now.",
        "Another year gone: {s} turned {v}.",
        "{P} age went up; it's {v} now.",
    ],
}

ATTRIBUTES["shoe_size"] = {
    "pool": "shoe_sizes", "who": "person", "answers": ["{v}", "size {v}"],
    "statements": [
        "{S} [wear|wears] a size {v} shoe.",
        "{P} shoe size is {v}.",
        "{S} [take|takes] a size {v} in shoes.",
        "In shoes, {s} [am|is] a size {v}.",
        "{P} feet are a size {v}.",
        "When buying shoes, {s} [look|looks] for size {v}.",
        "Size {v} is what fits {p} feet.",
        "{S} always [buy|buys] shoes in size {v}.",
        "{P} trainers are a size {v}.",
    ],
    "questions": [
        "What is {p} shoe size?",
        "What size shoe [do|does] {s} wear?",
        "What size [do|does] {s} take in shoes?",
        "Which shoe size fits {o}?",
        "Remind me of {p} shoe size.",
        "Do you remember what size {p} feet are?",
        "What size should I look for when buying shoes for {o}?",
        "{P} shoe size, what is it?",
    ],
}

# The value is an ordinal ("3rd"); the answer forms add the word and the bare number in code.
ATTRIBUTES["floor"] = {
    "pool": "floors", "who": "person", "answers": ["{v}", "{v} floor", "the {v} floor", "on the {v} floor"],
    "statements": [
        "{S} [live|lives] on the {v} floor.",
        "{P} apartment is on the {v} floor.",
        "{P} flat is up on the {v} floor.",
        "{S} [take|takes] the lift to the {v} floor to get home.",
        "Home for {o} is on the {v} floor of the building.",
        "The {v} floor is where {p} apartment is.",
        "{P} front door is on the {v} floor.",
        "{S} moved into a place on the {v} floor.",
        "You'll find {p} flat on the {v} floor.",
    ],
    "questions": [
        "Which floor [do|does] {s} live on?",
        "What floor is {p} apartment on?",
        "On which floor is {p} flat?",
        "Which floor should I go to for {p} place?",
        "Remind me which floor {s} [live|lives] on?",
        "Do you remember the floor {p} apartment is on?",
        "What floor is {p} front door on?",
        "{P} flat is on which floor?",
    ],
    "updates": [
        "{S} moved to a flat on the {v} floor.",
        "Actually, {p} apartment is on the {v} floor now.",
        "{S} changed flats and [am|is] on the {v} floor now.",
        "New place for {o}, this time on the {v} floor.",
    ],
}

ATTRIBUTES["phone"] = {
    "pool": "phones", "who": "person", "answers": ["{v}", "{a} {v}"],
    "statements": [
        "{S} [use|uses] {a} {v}.",
        "{P} phone is {a} {v}.",
        "{S} [have|has] {a} {v}.",
        "The phone in {p} pocket is {a} {v}.",
        "{S} bought {a} {v} a while back and still [use|uses] it.",
        "{P} mobile is {a} {v}.",
        "{S} [carry|carries] {a} {v} as {my} phone.",
        "For a phone, {s} [have|has] {a} {v}.",
        "{P} current handset is {a} {v}.",
    ],
    "questions": [
        "What phone [do|does] {s} use?",
        "What is {p} phone?",
        "Which phone [do|does] {s} have?",
        "What kind of mobile [do|does] {s} carry?",
        "Remind me what phone {s} [have|has]?",
        "Do you remember {p} handset?",
        "What model is {p} phone?",
        "{P} mobile, which one is it?",
    ],
    "updates": [
        "{S} upgraded to {a} {v}.",
        "Actually, {s} [have|has] {a} {v} now.",
        "{S} replaced the old phone with {a} {v}.",
        "New phone for {o}: {a} {v}.",
    ],
}

# The bridge of a two-hop question: an unnamed relation gets a name. Third person only, so no
# [first|third] branches. {r} is the bare relation noun and {ar} its article.
ATTRIBUTES["name"] = {
    "pool": "names", "who": "relation", "answers": ["{v}"],
    "statements": [
        "{S} is called {v}.",
        "{P} name is {v}.",
        "{V} is {p} name.",
        "{V} is {s}.",
        "{S} goes by {v}.",
        # Not "You should know {s} is named {v}": STATEMENT_LEADINS has "You should know that ",
        # and the two stacked into "You should know that you should know my sister is named Anna."
        "{S} is named {v}.",
        "The name of {s} is {v}.",
        "I have {ar} {r} named {v}.",
        "Everyone calls {s} {v}.",
        "I have {ar} {r}, and {my} name is {v}.",
    ],
    "questions": [
        "What is {p} name?",
        "What is {s} called?",
        "What's the name of {s}?",
        "Remind me what {s} is called?",
        "Do you remember {p} name?",
        "What name does {s} go by?",
        "{P} name, what is it?",
        "Can you tell me {p} name?",
        "What does everyone call {s}?",
    ],
}

ATTRIBUTES["wedding_year"] = {
    "pool": "years", "who": "person", "answers": ["{v}", "in {v}"],
    "statements": [
        "[We|{S}] got married in {v}.",
        "{P} wedding was in {v}.",
        "{S} tied the knot in {v}.",
        "{S} [have|has] been married since {v}.",
        "The year of {p} wedding was {v}.",
        "{P} wedding took place back in {v}.",
        "{S} walked down the aisle in {v}.",
        "It was {v} when {s} got married.",
        "{P} wedding anniversary dates back to {v}.",
    ],
    "questions": [
        "What year did {s} get married?",
        "When was {p} wedding?",
        "In which year did {s} tie the knot?",
        "Since when [have|has] {s} been married?",
        "Remind me what year {p} wedding was?",
        "Do you remember the year {s} got married?",
        "What year does {p} wedding anniversary date back to?",
        "{P} wedding, which year was it?",
    ],
}

ATTRIBUTES["grad_year"] = {
    "pool": "years", "who": "person", "answers": ["{v}", "in {v}", "class of {v}"],
    "statements": [
        "{S} graduated in {v}.",
        "{P} graduation was in {v}.",
        "{S} finished university in {v}.",
        "{S} got {my} degree in {v}.",
        "The year {s} graduated was {v}.",
        "{S} left university in {v} with a degree.",
        "{P} graduating class was the class of {v}.",
        "It was {v} when {s} graduated.",
        "{S} completed {my} studies in {v}.",
    ],
    "questions": [
        "What year did {s} graduate?",
        "When was {p} graduation?",
        "In which year did {s} finish university?",
        "When did {s} get {my} degree?",
        "Remind me what year {s} graduated?",
        "Do you remember when {s} finished {my} studies?",
        "Which graduating class was {s} in?",
        "{P} graduation, which year was it?",
    ],
}

ATTRIBUTES["gym_day"] = {
    "pool": "gym_days", "who": "person", "answers": ["{v}", "on {v}"],
    "statements": [
        "{S} [go|goes] to the gym on {v}.",
        "{P} gym days are {v}.",
        "{S} [work|works] out on {v}.",
        "{V} are when {s} [hit|hits] the gym.",
        "{S} [have|has] gym sessions booked on {v}.",
        "On {v}, {s} [am|is] at the gym.",
        "{P} training schedule is {v}.",
        "{S} [train|trains] at the gym every week on {v}.",
        "Gym time for {o} is {v}.",
    ],
    "questions": [
        "When [do|does] {s} go to the gym?",
        "What are {p} gym days?",
        "Which days [do|does] {s} work out?",
        "On which days [am|is] {s} at the gym?",
        "Remind me when {s} [train|trains]?",
        "Do you remember {p} training schedule?",
        "Which days are {p} gym sessions booked on?",
        "{P} gym days, which are they?",
    ],
    "updates": [
        "{S} moved {my} gym days to {v}.",
        "Actually, {s} [go|goes] to the gym on {v} now.",
        "New gym schedule for {o}: {v}.",
        "{S} changed things around and now [train|trains] on {v}.",
    ],
}

ATTRIBUTES["wifi_password"] = {
    "pool": "passwords", "who": "person", "answers": ["{v}"],
    "statements": [
        "{P} wifi password is {v}.",
        "The password for {p} wifi is {v}.",
        "{P} home wifi uses the password {v}.",
        "To get on {p} wifi, type {v}.",
        "{S} set the wifi password to {v}.",
        "The wifi at {p} place has the password {v}.",
        "Guests at {p} place connect to the wifi with {v}.",
        "{P} wireless network password is {v}.",
        "Write this down: {p} wifi password is {v}.",
    ],
    "questions": [
        "What is {p} wifi password?",
        "What's the password for {p} wifi?",
        "What do I type to get on {p} wifi?",
        "What password does {p} home wifi use?",
        "Remind me of {p} wifi password.",
        "Do you remember the password for the wifi at {p} place?",
        "What did {s} set the wifi password to?",
        "{P} wireless network password, what is it?",
    ],
    "updates": [
        "{S} changed the wifi password to {v}.",
        "Actually, {p} wifi password is {v} now.",
        "New wifi password at {p} place: {v}.",
        "{S} reset the router, so the wifi password is now {v}.",
    ],
}

ATTRIBUTES["door_code"] = {
    "pool": "door_codes", "who": "person", "answers": ["{v}"],
    "statements": [
        "{P} door code is {v}.",
        "The code for {p} front door is {v}.",
        "To get into {p} building, punch in {v}.",
        "{P} building entry code is {v}.",
        "{S} [use|uses] the code {v} to get in at home.",
        "The keypad at {p} door takes {v}.",
        "{P} entry code is {v}.",
        "If you need to get into {p} place, the code is {v}.",
        "{S} set {my} door code to {v}.",
    ],
    "questions": [
        "What is {p} door code?",
        "What's the code for {p} front door?",
        "What do I punch in to get into {p} building?",
        "What is {p} building entry code?",
        "Remind me of {p} door code.",
        "Do you remember the code for {p} place?",
        "Which code does the keypad at {p} door take?",
        "{P} entry code, what is it?",
    ],
    "updates": [
        "{S} changed the door code to {v}.",
        "Actually, {p} door code is {v} now.",
        "New code for {p} front door: {v}.",
        "The building reset the codes, so {p} entry code is now {v}.",
    ],
}

ATTRIBUTES["parking_spot"] = {
    "pool": "parking_spots", "who": "person", "answers": ["{v}", "spot {v}", "bay {v}", "space {v}"],
    "statements": [
        "{P} parking spot is {v}.",
        "{S} [park|parks] in spot {v}.",
        "{P} car goes in bay {v}.",
        "The parking space assigned to {o} is {v}.",
        "{S} [have|has] parking space {v} in the garage.",
        "In the car park, {p} spot is {v}.",
        "{P} assigned bay is {v}.",
        "Look for {p} car in space {v}.",
        "{S} always [leave|leaves] the car in spot {v}.",
    ],
    "questions": [
        "What is {p} parking spot?",
        "Which spot [do|does] {s} park in?",
        "Which bay does {p} car go in?",
        "What parking space is assigned to {o}?",
        "Remind me of {p} parking space.",
        "Do you remember {p} assigned bay?",
        "Where in the car park is {p} spot?",
        "{P} parking bay, which one is it?",
    ],
    "updates": [
        "{S} got moved to parking spot {v}.",
        "Actually, {p} parking spot is {v} now.",
        "New parking space for {o}: {v}.",
        "They reassigned the garage, so {p} bay is now {v}.",
    ],
}

# ----- attributes of a pet that is itself the subject ("my dog", "my cat Mochi") --------------------------
# Third person only. "only" restricts the attribute to some pet relations: a cat has no dog breed.

ATTRIBUTES["breed"] = {
    "pool": "breeds", "who": "pet", "only": ["dog", "puppy"], "answers": ["{v}", "{a} {v}"],
    "statements": [
        "{S} is {a} {v}.",
        "{P} breed is {v}.",
        "{S} is a purebred {v}.",
        "As for breed, {s} is {a} {v}.",
        "The vet lists {s} as {a} {v}.",
        "{S} happens to be {a} {v}.",
        "Breed-wise, {s} is {a} {v}.",
        "On paper, {s} is registered as {a} {v}.",
        "If you're wondering about the breed, {s} is {a} {v}.",
    ],
    "questions": [
        "What breed is {s}?",
        "What is {p} breed?",
        "What breed does the vet list {s} as?",
        "Which breed does {s} belong to?",
        "Remind me what breed {s} is?",
        "Do you remember {p} breed?",
        "Breed-wise, what is {s}?",
        "{P} breed, what is it?",
    ],
}

ATTRIBUTES["fav_toy"] = {
    "pool": "pet_toys", "who": "pet", "answers": ["{v}", "{a} {v}", "the {v}"],
    "statements": [
        "{P} favourite toy is {a} {v}.",
        "{S} won't go anywhere without {my} {v}.",
        "{S} loves {my} {v} more than any other toy.",
        "The toy {s} likes best is {a} {v}.",
        "{S} is obsessed with {a} {v}.",
        "{P} favorite plaything is {a} {v}.",
        "Nothing keeps {o} happier than {a} {v}.",
        "Of all the toys, {s} always picks the {v}.",
        "{S} sleeps next to {my} {v} every night.",
    ],
    "questions": [
        "What is {p} favourite toy?",
        "Which toy does {s} like best?",
        "What toy is {s} obsessed with?",
        "What's {p} favorite plaything?",
        "Remind me of {p} favourite toy.",
        "Do you remember which toy {s} loves most?",
        "What toy does {s} always pick?",
        "{P} favourite toy, what is it?",
    ],
}

ATTRIBUTES["fav_treat"] = {
    "pool": "pet_treats", "who": "pet", "answers": ["{v}"],
    "statements": [
        "{P} favourite treat is {v}.",
        "{S} goes crazy for {v}.",
        "{S} will do anything for {v}.",
        "The treat {s} loves most is {v}.",
        "{S} begs for {v} more than anything.",
        "As a reward, {s} gets {v}.",
        "Nothing motivates {o} like {v}.",
        "{P} favorite snack is {v}.",
        "When it's treat time, {s} wants {v}.",
    ],
    "questions": [
        "What is {p} favourite treat?",
        "What does {s} go crazy for?",
        "Which treat does {s} love most?",
        "What's {p} favorite snack?",
        "Remind me of {p} favourite treat.",
        "Do you remember what {s} begs for?",
        "What should I use as a reward for {o}?",
        "{P} favourite treat, what is it?",
    ],
}

# ----- the conversational layer ------------------------------------------------------------------------------
# Added 2026-09-19 because the A9 transcript failed on the way people actually write
# (`docs/log/2026-09-19.md`, "the judged A9 transcript"): the reader answered "whippet" when
# asked the dog's *name* after "My dog is a whippet named Quillon", and refused "Who plays the
# bagpipes?" after "My neighbour Tavish plays the bagpipes". Both sentences say two things at
# once, and the world above says exactly one thing per sentence in a fixed frame.
#
# Everything here is drawn only when ``ToldWorld(conversational_frac > 0)``, and it is held out
# the same way: these templates are partitioned per split like the ones above, and the pools are
# untouched. At ``conversational_frac=0`` none of it is read and the corpus is the old one,
# byte for byte.
#
# Three slot names are new and only these templates use them:
#   {v2} {V2} {a2} {A2}   the second attribute's value, capitalised, and its indefinite article
#   {sp}                  a *subject* pronoun referring back to the subject: "I"/"she"/"he"/
#                         "they"/"it". Because "they" takes a plural verb, every template that
#                         uses {sp} puts the verb in the past tense, where English does not
#                         inflect: "she moved" and "they moved" are both right.
#   {time}                one of TIME_PHRASES, stable for a subject within a conversation
# and {r}/{ar} (the bare relation and its article) are the ones the "name" attribute already uses.

# A closed class, like the relation words: shared by every split, held out from nothing.
TIME_PHRASES = [
    "every week", "most evenings", "at the weekend", "most mornings", "every morning",
    "after work", "most weekends", "twice a week", "every other day", "in the evenings",
]

# Two attributes of one subject, stated by one sentence. ``attrs`` is [first, second]: the first
# fills {v} and the second {v2}. A family applies to a subject when the subject can have *both*
# attributes and has been told neither, so "name" families land only on an unnamed relation or
# pet, which is what an appositive is ("My neighbour Tavish plays the bagpipes").
# ``questions`` asks for one of the pair by naming the other, and is keyed by the position of the
# attribute it asks for; such a template must not contain that attribute's own slot.
CONVERSATIONAL: list[dict] = [
    {
        "name": "job_and_employer",
        "attrs": ["job", "employer"],
        "statements": [
            "[I'm|{S} is] {a} {v} at {v2}.",
            "{S} [work|works] as {a} {v} at {v2}.",
            "{S} [am|is] {a} {v} over at {v2}.",
            "{P} job is {v}, at a firm called {v2}.",
            "{V2} took {oo} on as {a} {v}.",
            "{S} [have|has] been {a} {v} at {v2} for a while now.",
        ],
        "updates": [
            "Actually, {s} switched jobs last month. [I'm|{S} is] {a} {v} at {v2} now.",
            "{S} changed jobs and now [work|works] as {a} {v} at {v2}.",
            "New job for {o}: {a} {v} at {v2}.",
            "Scratch that, {s} [work|works] as {a} {v} at {v2} now.",
            "{S} left that behind and [am|is] {a} {v} at {v2} now.",
            "{S} [am|is] somewhere new: {a} {v} at {v2}.",
            "News on the work front. {S} [am|is] {a} {v} at {v2} now.",
        ],
    },
    {
        "name": "city_and_job",
        "attrs": ["city", "job"],
        "statements": [
            "{S} [live|lives] in {v} and [work|works] as {a2} {v2}.",
            "[I'm|{S} is] based in {v}, working as {a2} {v2}.",
            "{S} [am|is] {a2} {v2} living in {v}.",
            "Home for {o} is {v}, and the job is {v2}.",
            "{S} [work|works] as {a2} {v2} and [live|lives] in {v}.",
            "{S} [am|is] in {v} these days, working as {a2} {v2}.",
        ],
    },
    {
        "name": "employer_and_city",
        "attrs": ["employer", "city"],
        "statements": [
            "{S} [work|works] at {v} and [live|lives] in {v2}.",
            "{S} [am|is] with {v}, based in {v2}.",
            "{S} [have|has] a job at {v} and a flat in {v2}.",
            "{S} moved to {v2} for a job at {v}.",
            "{S} [am|is] at {v} and living in {v2}.",
            "{P} employer is {v}, and {my} home is {v2}.",
        ],
    },
    {
        "name": "hometown_and_city",
        "attrs": ["hometown", "city"],
        "statements": [
            "{S} grew up in {v} but [live|lives] in {v2} now.",
            "{S} [am|is] from {v} originally and [live|lives] in {v2} these days.",
            "Originally from {v}, {s} now [call|calls] {v2} home.",
            "{S} left {v} and settled in {v2}.",
            "{S} grew up in {v} and now [live|lives] in {v2}.",
            "{V} is where {s} grew up; {v2} is home now.",
        ],
    },
    {
        "name": "food_and_drink",
        "attrs": ["fav_food", "fav_drink"],
        "statements": [
            "{P} go-to meal is {v} with {v2}.",
            "{S} could live on {v} and {v2}.",
            "Give {o} {v} and {v2} and [I'm|{s} is] happy.",
            "{P} favourite food is {v}, and {my} favourite drink is {v2}.",
            "{S} always [order|orders] {v} with {v2}.",
            "{P} favourite meal is {v}, washed down with {v2}.",
        ],
    },
    {
        # The speaker's pet, named in the same breath as what it is.
        "name": "pet_kind_and_name",
        "attrs": ["pet_species", "pet_name"],
        "aux": {"pet_name": "pet"},
        "statements": [
            "{S} [have|has] {a} {v} named {v2}.",
            "{S} [have|has] {a} {v} called {v2}.",
            "{P} pet is {a} {v} called {v2}.",
            "{S} adopted {a} {v} and called it {v2}.",
            "{S} [live|lives] with {a} {v} named {v2}.",
            "There's {a} {v} at {p} place called {v2}.",
        ],
    },
    {
        # "My dog is a whippet named Quillon." -- the A9 sentence, verbatim in shape. Weighted up
        # because only an unnamed dog can carry it, which is one subject draw in sixty.
        "name": "breed_and_name",
        "attrs": ["breed", "name"],
        "weight": 4,
        "statements": [
            "{S} is {a} {v} named {v2}.",
            "{S} is {a} {v} called {v2}.",
            "{S} is {a} {v}, and {my} name is {v2}.",
            "{S} is {a} {v} who goes by {v2}.",
            "{S} answers to {v2} and is {a} {v}.",
            "{P} name is {v2}, and the breed is {v}.",
        ],
    },
    {
        # The four families below name a relation in passing. Only an *unnamed* relation can
        # carry one, and it competes with every family a relation also fits, so they are
        # weighted up: these are the appositives the A9 transcript could not read back.
        "name": "name_and_city",
        "attrs": ["name", "city"],
        "weight": 3,
        "statements": [
            "{S} {v} [live|lives] in {v2}.",
            "{S} is called {v} and {sp} moved to {v2} a while back.",
            "{V}, {s}, [live|lives] in {v2}.",
            "It's {v}, {s}, who [live|lives] in {v2}.",
            "{V} is {p} name, and {my} home is {v2}.",
            "{S} {v} [have|has] been living in {v2} for a while.",
        ],
    },
    {
        "name": "name_and_job",
        "attrs": ["name", "job"],
        "weight": 3,
        "statements": [
            "{S} {v} [work|works] as {a2} {v2}.",
            "{S} is called {v} and {sp} trained as {a2} {v2}.",
            "{V}, {s}, [am|is] {a2} {v2}.",
            "It's {v}, {s}, who [work|works] as {a2} {v2}.",
            "{S} {v} [earn|earns] a living as {a2} {v2}.",
            "{S} {v} [am|is] {a2} {v2} by trade.",
        ],
    },
    {
        # "My neighbour Tavish plays the bagpipes every Sunday morning." -- and the question the
        # transcript asked back, "Who plays the bagpipes?", which needs the name out of a
        # sentence that is about the instrument.
        "name": "name_and_instrument",
        "attrs": ["name", "instrument"],
        "time": True,
        "weight": 3,
        "statements": [
            "{S} {v} [play|plays] the {v2} {time}.",
            "{S} is called {v} and {sp} took up the {v2} a while back.",
            "{V}, {s}, [play|plays] the {v2} {time}.",
            "It's {v}, {s}, who [play|plays] the {v2} {time}.",
            "{S} {v} [have|has] played the {v2} for years.",
            "{S} {v} [practise|practises] the {v2} {time}.",
        ],
        "questions": {
            0: [
                "Who plays the {v2}?",
                "Who plays the {v2} {time}?",
                "Remind me who plays the {v2}?",
                "Who did I say plays the {v2}?",
                "Who is the one who plays the {v2}?",
                "Who in my life plays the {v2}?",
            ],
        },
    },
    {
        "name": "name_and_allergy",
        "attrs": ["name", "allergy"],
        "weight": 3,
        "statements": [
            "{V}, {s}, [am|is] allergic to {v2}.",
            "{S} {v} [am|is] allergic to {v2}.",
            "{S} is called {v} and {sp} reacted badly to {v2} once.",
            "It's {v}, {s}, who [am|is] allergic to {v2}.",
            "{S} {v} [have|has] an allergy to {v2}.",
            "{S} {v} can't be around {v2} because of an allergy.",
        ],
        "questions": {
            0: [
                "Who is allergic to {v2}?",
                "Remind me who is allergic to {v2}?",
                "Who did I say was allergic to {v2}?",
                "Who has an allergy to {v2}?",
                "Who reacts badly to {v2}?",
                "Who in my life is allergic to {v2}?",
            ],
        },
    },
    {
        "name": "name_and_birthday",
        "attrs": ["name", "birthday"],
        "statements": [
            "{S} is called {v} and {my} birthday is {v2}.",
            "{S} {v} was born on {v2}.",
            "{V}, {s}, [have|has] a birthday on {v2}.",
            "{V} is {p} name, and {my} birthday is {v2}.",
            "{S} {v} [celebrate|celebrates] {my} birthday on {v2}.",
            "It's {v}, {s}, whose birthday is {v2}.",
        ],
    },
]

# Chat phrasings of an attribute on its own: the question forms people type ("What is my job
# these days?"), the narrative changes they tell ("Actually, I switched jobs last month.") and a
# few statements in the same register. Attached here rather than written into ATTRIBUTES above so
# that the old templates, and their per-split partition, are untouched.
_CONVERSATIONAL_ATTRIBUTES: dict[str, dict[str, list[str]]] = {
    "city": {
        "conv_questions": [
            "Which city [do|does] {s} live in now?",
            "Where [am|is] {s} living these days?",
            "Where's home for {o} now?",
            "What city [am|is] {s} in at the moment?",
            "Where [do|does] {s} live now?",
            "Remind me which city {s} [am|is] in now?",
        ],
        "conv_updates": [
            "{S} moved to {v} last spring, so that's home now.",
            "{S} [have|has] moved: it's {v} now.",
            "Actually, {s} [live|lives] in {v} these days.",
            "Change of address for {o}: {v}.",
            "{S} packed up and moved to {v}.",
            "{S} [have|has] a new address: {v}.",
            "Change of address. {S} [live|lives] in {v} now.",
        ],
    },
    "job": {
        "conv_questions": [
            "What is {p} job these days?",
            "What [do|does] {s} do these days?",
            "What's {p} line of work?",
            "What [am|is] {s} doing for work now?",
            "What [do|does] {s} do, job-wise?",
            "Remind me what {s} [do|does] for work now?",
        ],
        "conv_updates": [
            "Actually, {s} switched jobs last month. [I'm|{S} is] {a} {v} now.",
            "{S} changed jobs recently and now [work|works] as {a} {v}.",
            "Scratch that, {s} [work|works] as {a} {v} now.",
            "{S} handed in {my} notice and [am|is] {a} {v} now.",
            "That's out of date: {s} [am|is] {a} {v} these days.",
            "{S} [am|is] doing something else now: {a} {v}.",
            "A change at work. {S} [am|is] {a} {v} now.",
        ],
    },
    "employer": {
        "conv_questions": [
            "Which firm [do|does] {s} work for?",
            "What's the name of the firm {s} [work|works] for?",
            "Who [do|does] {s} work for these days?",
            "Which company [am|is] {s} at now?",
            "What firm [do|does] {s} work at now?",
            "Remind me who {s} [work|works] for these days?",
        ],
        "conv_updates": [
            "{S} moved on from there. [I'm|{S} is] at {v} now.",
            "Actually, {s} [am|is] with {v} these days.",
            "New place of work for {o}: {v}.",
            "{S} jumped ship to {v}.",
            "{S} started somewhere new: {v}.",
            "{S} [am|is] over at {v} now.",
            "News from work. {S} [am|is] at {v} now.",
        ],
    },
    "fav_food": {
        "conv_questions": [
            "What's {p} favourite dish these days?",
            "What [do|does] {s} like to eat most now?",
            "Which dish [am|is] {s} into at the moment?",
            "What's {p} go-to meal?",
            "What [do|does] {s} want to eat these days?",
            "What's the dish {s} [keep|keeps] going back to?",
        ],
        "conv_updates": [
            "Scratch that, {p} favourite dish is {v} these days.",
            "{P} favourite has changed: it's {v} now.",
            "Actually, {s} [am|is] all about {v} now.",
            "The old favourite got boring; {p} favourite dish is {v} now.",
            "{S} went off that; {p} favourite dish is {v} now.",
            "New favourite for {o}: {v}.",
            "Tastes have moved on. {P} favourite dish is {v} now.",
        ],
    },
    "pet_species": {
        "conv_statements": [
            "{S} [have|has] {a} {v} at home.",
            "There's {a} {v} at {p} place.",
            "{S} recently got {a} {v}.",
            "{S} [have|has] ended up with {a} {v}.",
            "{S} took in {a} {v} not long ago.",
            "The animal at {p} place is {a} {v}.",
        ],
        "conv_questions": [
            "What kind of animal [do|does] {s} have at home?",
            "What sort of pet [am|is] {s} keeping?",
            "What pet [do|does] {s} have these days?",
            "Remind me what animal lives at {p} place?",
            "Remind me what sort of pet {s} [have|has]?",
            "What animal [am|is] {s} looking after these days?",
        ],
    },
    "breed": {
        "conv_questions": [
            "What kind of {r} do I have?",
            "What breed of {r} do I have?",
            "Remind me what kind of {r} I have?",
            "What sort of {r} did I say I had?",
            "Which breed is {s}?",
            "What sort of {r} do I have at home?",
        ],
    },
    "name": {
        "conv_questions": [
            "What is the name of {s} again?",
            "Remind me of the name of {s}?",
            "What is {s} called again?",
            "What did I say {s} was called?",
            "Remind me what {s} goes by?",
            "What was the name of {s} again?",
        ],
    },
    "instrument": {
        "conv_questions": [
            "What [do|does] {s} play?",
            "Which instrument [am|is] {s} into?",
            "What [am|is] {s} learning to play?",
            "Remind me which instrument {s} [have|has] taken up?",
            "What instrument [do|does] {s} play these days?",
            "Remind me what {s} [play|plays]?",
        ],
    },
    "wifi_password": {
        "conv_statements": [
            "The wifi password at {p} flat is {v}.",
            "Write this down, the wifi at {p} place is {v}.",
            "{P} wifi at home is {v}, in case you need it.",
            "Put {v} in for the wifi at {p} flat.",
            "For the wifi at {p} flat, use {v}.",
            "The wifi at {p} flat needs {v}.",
        ],
        "conv_questions": [
            "Remind me of the wifi password at {p} flat?",
            "What was {p} wifi password again?",
            "I need the wifi password for {p} place, what is it?",
            "Can you give me {p} wifi password?",
            "What's the wifi password at {p} place again?",
            "How do I get on the wifi at {p} flat?",
        ],
    },
    "birthday": {
        "conv_questions": [
            "When is {p} birthday again?",
            "Remind me when {s} [have|has] {my} birthday?",
            "What's the date of {p} birthday?",
            "When [do|does] {s} have {my} birthday?",
            "Remind me of {p} birthday again?",
            "What day is {p} birthday on again?",
        ],
    },
}

for _attr, _kinds in _CONVERSATIONAL_ATTRIBUTES.items():
    ATTRIBUTES[_attr].update(_kinds)
del _attr, _kinds


# ----- wrappers ---------------------------------------------------------------------------------------------
# {stmt} is a statement rendered mid-sentence (lower-case start unless it begins with "I" or a
# name); {Stmt} is the statement as a sentence of its own.

CORRECTIONS = [
    "Sorry, I got that wrong: {stmt}",
    "Correction: {stmt}",
    "Wait, that's not right. {Stmt}",
    "Actually, scratch that, {stmt}",
    "I misspoke earlier. {Stmt}",
    "Let me fix that: {stmt}",
    "Small mistake on my part. {Stmt}",
    "No wait, {stmt}",
    "I need to correct myself: {stmt}",
    "Ignore what I said before. {Stmt}",
]

STATEMENT_LEADINS = [
    "By the way, ", "Oh, and ", "Just so you know, ", "FYI, ", "Also, ", "One more thing: ", "For the record, ",
    "Before I forget, ", "Quick note: ", "In case it comes up, ", "Fun fact: ", "You should know that ",
    "Worth remembering: ", "Random detail: ", "Not sure I mentioned it, but ", "While I think of it, ",
    "Something to keep in mind: ", "Here's one for you: ",
]

QUESTION_LEADINS = [
    "Quick question: ", "Hey, ", "One more thing: ", "Okay, so ", "Sorry to ask again, but ", "Just checking: ",
    "Out of curiosity, ", "Help me out here: ", "Before I forget, ", "Random question: ", "Testing your memory: ",
    "Let's see if you remember: ", "Pop quiz: ", "Alright, ",
]

# ----- noise: lines with nothing worth storing ----------------------------------------------------------------
# Greetings, acknowledgements, fillers, meta-talk, reactions, questions to the assistant and
# commands. Many are declarative on purpose: a gate that only learned "a question mark means
# noise" would pass on a bank of questions and fail on "that makes sense". None states a lasting
# fact about the speaker or anyone the speaker knows.

NOISE_FIXED = {
    "greeting": _lines("""
hi; hello; hey; hey there; hi there; hello again; good morning; good afternoon; good evening; morning; evening
hiya; howdy; yo; hey hey; hi again; hello hello; greetings; hey, you there; good to see you; long time no chat
I'm back; back again; me again; hey, it's me; alright, I'm here; okay, I'm back at my desk; hello, anyone home
good night; night night; bye for now; see you later; talk soon; catch you later; goodbye; bye; take care
I'm off, see you tomorrow; that's me done for today; signing off; have a good one; until next time
"""),
    "acknowledgement": _lines("""
ok thanks; okay; ok; got it; cool, thanks; perfect; sounds good; alright; thanks a lot; cheers; noted; makes sense
fair enough; okay great; that works; thank you; thanks so much; great, thank you; understood; right; I see
ah, I see; ah okay; yep; yes; yeah; yup; sure; sure thing; of course; no problem; no worries; all good
that's fine; fine by me; works for me; good to know; nice one; brilliant; lovely; wonderful; much appreciated
thanks, that helps; that's helpful; that's exactly what I needed; thanks for that; appreciate it; you're a star
okay, that clears it up; that makes sense now; right, got you; aha; oh right; oh okay; mm-hm; uh-huh; roger that
"""),
    "filler": _lines("""
hmm let me think; hmm; um; uh; uh, hold on; one sec; wait; so; anyway; let me see; give me a moment; where was I
never mind; brb; hang on; hold on a second; just a minute; bear with me; let me think about that; er
what was I going to say; it's on the tip of my tongue; I lost my train of thought; now where did I put that
okay, where were we; right, so; well; well then; so yeah; you know; I mean; like I was saying; moving on
let me get back to you on that; give me a second to think; thinking; still thinking; nope, it's gone
I'll remember in a minute; it'll come to me; ugh, I forgot what I wanted; hmm, not sure; hm, interesting
"""),
    "meta": _lines("""
I'll ask you something in a bit; let's change the subject; that's all for now; I had a question but I forgot it
just testing if this works; are you still there; let's start over; ignore that last message; sorry, typo
oops, wrong window; that was meant for someone else; disregard that; let me rephrase; let me try that again
I'll come back to this later; we can pick this up tomorrow; I don't have anything else right now
that's everything from me; nothing more to add; I think we're done here; okay, new topic; let's move on
I'm just thinking out loud; don't mind me; I'm only rambling; this is just small talk; no need to reply to that
sorry, I pressed enter too early; oops, sent that by mistake; pretend I didn't say that; scratch that, never mind
I was talking to myself there; that wasn't really a question; you don't need to remember that
this conversation is getting long; I should probably get back to work; let me grab a coffee first
"""),
    "reaction": _lines("""
lol that's funny; haha; hahaha; wow; no way; oh nice; ugh; yikes; awesome; that's wild; omg; whoa; oh no; oh dear
that's hilarious; you crack me up; good one; nice; neat; sweet; cool; so cool; amazing; incredible; unbelievable
seriously; really; are you serious; you're kidding; get out of here; huh; oh wow; oh come on; bummer; shame
that's a pity; how annoying; typical; figures; well, that's life; it is what it is; can't complain; could be worse
fingers crossed; touch wood; here goes nothing; wish me luck; phew; finally; at last; about time; hooray; yay
that made my day; I needed that laugh; love it; not bad; not bad at all; meh; eh; whatever; so it goes
"""),
    "chitchat": _lines("""
how are you; how's it going; how are you doing today; what's up; how's your day; what's new; you doing okay
having a good day; how have you been; what are you up to; busy day; still awake; everything alright over there
it's been one of those days; what a day; what a week; is it Friday yet; I can't believe it's already this late
time flies; I should go to bed; I need a break; I need more coffee; I could use a nap; I'm so tired right now
it's freezing in here right now; it's raining again; nice weather today; finally some sunshine; what a storm
the traffic was terrible this morning; the train was late again; my tea has gone cold; I'm starving
lunch was good today; I'm procrastinating; I'm bored; nothing much going on; same old, same old
just killing time; I'm waiting for a call; the internet is slow today; my screen just froze for a second
"""),
    "ask_assistant": _lines("""
can you help me with something; what can you do; are you able to do maths; do you ever sleep; are you a robot
what's your name; who made you; do you remember everything; how does your memory work; can you keep a secret
what's the boiling point of water; how many ounces are in a cup; how many grams in a pound; what's fifteen percent of eighty
how do I boil an egg; how long do I roast a chicken; how do you spell necessary; what's a synonym for happy
is a tomato a fruit; why is the sky blue; how far away is the moon; how many legs does a spider have
what's the square root of one hundred and forty-four; what does ubiquitous mean; how do I tie a bow tie
what rhymes with orange; who painted the ceiling of that famous chapel; how many bones are in the human body
what's the plural of octopus; how do I remove a red wine stain; what's the fastest land animal
how do I convert Celsius to Fahrenheit; how many days are in a leap year; what causes thunder
can you explain how vaccines work; what's the difference between weather and climate; how do planes stay up
what year did the first moon landing happen; how do I fold a fitted sheet; how many players are on a cricket team
what's a good stretch for a stiff neck; how long should I steep black tea; what's the tallest mountain on Earth
is it safe to eat raw cookie dough; how do I get rid of hiccups; why do cats purr; do fish sleep
how do noise-cancelling headphones work; what is the speed of light; how many continents are there
can you recommend a good podcast; any tips for falling asleep faster; what should I cook tonight
what's a quick lunch idea; how do I start running; how often should I water a cactus; what is a haiku
"""),
}

# Commands: "{carrier}" x "{task}". Carriers and tasks are each held out, so an evaluation
# command shares neither its frame nor its content with a training one. {t} is the task as a
# bare verb phrase, {T} the same with a capital.
# Every carrier is second person, because the tasks are ("tell me a joke", "quiz me on capital
# cities"): a "let's {t}" or "help me {t}" frame produces "let's tell me a story".
NOISE_CARRIERS = [
    "can you {t}?", "could you {t} for me?", "please {t}.", "I need you to {t}.", "{T}.", "{T}, please.",
    "would you mind if I asked you to {t}?", "help me out: {t}.", "when you get a chance, {t}.",
    "any chance you could {t}?", "I was hoping you could {t}.", "could you {t} real quick?",
    "time to {t}.", "go ahead and {t}.", "would you {t}?", "I'd like you to {t}.", "quick favour: {t}.",
    "next up, {t}.", "okay, now {t}.", "do me a favour and {t}.", "if you can, {t}.",
    "be a dear and {t}.", "would it be possible to {t}?", "hey, {t}.",
]
NOISE_TASKS = _lines("""
set a timer for ten minutes; set an alarm for seven tomorrow; start a stopwatch; flip a coin; roll a dice
pick a number between one and fifty; tell me a joke; tell me a riddle; tell me a fun fact; tell me a story
write a haiku about rain; write a limerick about a goat; make up a tongue twister; suggest a name for a boat
summarise this article; summarise that in one sentence; shorten this paragraph; proofread this sentence
fix the grammar in this message; make this email sound friendlier; make this sound more formal
rewrite this as bullet points; turn this into a table; translate this into plain language
explain that more simply; explain it like I'm five; give me an example; give me the short version
convert this to a PDF; convert inches to centimetres; convert this recipe to metric; double this recipe
draft a thank-you note; draft a polite reminder; draft an out-of-office reply; write a packing list for a weekend
plan a workout for today; suggest a stretching routine; recommend a film for tonight; recommend a board game
suggest a gift for a teacher; brainstorm names for a band; brainstorm ideas for a party; outline a short speech
check this sum for me; add these numbers up; work out the tip on this bill; split this bill three ways
count the words in this text; alphabetise this list; sort these by date; remove the duplicates from this list
generate a random password; come up with a slogan; draw up a chore rota; make a shopping list for pancakes
walk me through changing a tyre; walk me through resetting a router; show me how to fold a paper crane
read that back to me; repeat that last part; say that again more slowly; spell that out for me
start over from the beginning; skip to the next step; go back one step; pause for a moment; continue where we left off
clear the screen; open a new note; save this draft; undo that; try again; forget that last request
play some white noise; play rock paper scissors with me; quiz me on capital cities; test me on the times tables
pick between these two fonts; compare these two options; list the pros and cons; rank these from best to worst
""")

# Small decorations that multiply the surface forms; closed-class, shared by every split.
NOISE_PREFIXES = ["", "", "", "", "ok ", "hey, ", "um, ", "so, ", "right, ", "alright, ", "oh, ", "well, "]
NOISE_SUFFIXES = ["", "", "", "", "", " thanks", " please", " lol", " haha", " if that's okay"]
