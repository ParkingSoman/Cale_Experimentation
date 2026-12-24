#!/usr/bin/env python3
"""Expanded 870+ Item Non-Circular Benchmark, 1,000+ Doc Multi-Hop Lookup Engine & Lossless Subword Remapper.

ZERO external datasets. ZERO scipy. Bit-for-bit `0.0` determinism.
Provides:
  1. Expanded strictly read-only Practical Intelligence benchmark (`872` items total):
       - `closed_book_facts`     (160 items: unambiguous world/science/history/geography/tech facts)
       - `open_book_facts`       (160 items: single-passage open-book twins)
       - `open_book_distractor`  (160 items: top-3 competing passages with 2 close topic distractors!)
       - `open_book_novel`       (128 items: brand-new unmemorizable counterfactuals + conflict facts, 95% CIs!)
       - `multi_hop_open_book`   (64 items: 2-hop chains combining Passage A + Passage B)
       - `pure_reasoning`        (150 items: 50 math, 50 logic, 50 self-contained Python code traces — ALL auto-verified!)
       - `scratchpad_math`       (50 items: word-problem -> expression parsing + 0-byte Python evaluator)
  2. Real `1,000+`-document local search corpus + BM25/Subword Retriever + Iterative Multi-Hop Lookup Loop:
       - Single-hop automatic entropy-triggered retrieval (calibrated ONLY on Teacher's own entropy!)
       - 2-hop iterative entity-bridge retrieval (retrieve Hop 1 -> extract bridge entity -> retrieve Hop 2!)
       - Top-3 passage feeding (real distractor pressure, zero oracle cheating!)
  3. Lossless Byte-Level Subword Fallback Remapper (`SubwordFallbackVocab`):
       - Given ANY kept token ID list `V_keep` (containing the 256 byte tokens + special tokens),
         losslessly encodes any UTF-8 string into kept compact IDs `0..len(V_keep)-1` with ZERO `<UNK>` tokens,
         enabling physically shrunk `embed_tokens` / `lm_head` tables down to `V_keep = 4,096` (`0.52M` params!).
  4. Apples-to-apples Bits-Per-Byte (BPB) evaluator on Milestone-1's 5 held-out suites (`eval_bundle.pt`:
     `prose / code / math / foreign_struct / weird_stress`) — fixes Stage 2's silent `{}` key bug!
"""
import argparse
import json
import math
import os
import re
import sys
import time
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)


# =============================================================================
# 1. Expanded 872-Item Strictly Read-Only Practical Intelligence Suites
# =============================================================================
def _build_160_paired_facts() -> List[Tuple[str, str, str, str]]:
    """Return 160 `(question, answer, reference_snippet, topic)` tuples across 8 topics (20 each)."""
    items = [
        # --- Geography & Capitals (20) ---
        ("What is the capital city of Japan?", "Tokyo",
         "Kyoto served as the imperial capital for centuries, while Tokyo on Honshu is the modern capital of Japan.", "geo"),
        ("What is the capital city of Australia?", "Canberra",
         "Although Sydney and Melbourne are larger cities, Canberra was purpose-built as the capital of Australia.", "geo"),
        ("What is the capital city of Canada?", "Ottawa",
         "Toronto is Canada's financial hub, whereas Ottawa in Ontario serves as the national capital.", "geo"),
        ("What is the capital city of Brazil?", "Brasilia",
         "Rio de Janeiro held the capital until 1960, when Brasilia became the federal capital of Brazil.", "geo"),
        ("What is the capital city of Egypt?", "Cairo",
         "Alexandria overlooks the Mediterranean, while Cairo near the Nile Delta is the capital of Egypt.", "geo"),
        ("What is the capital city of Kenya?", "Nairobi",
         "Mombasa is Kenya's main coastal port, whereas Nairobi in the highlands is the capital city.", "geo"),
        ("What is the capital city of Turkey?", "Ankara",
         "Istanbul spans two continents, while Ankara in central Anatolia is the capital of Turkey.", "geo"),
        ("What is the capital city of Switzerland?", "Bern",
         "Zurich and Geneva are larger financial centers, while Bern is the de facto capital of Switzerland.", "geo"),
        ("What is the capital city of New Zealand?", "Wellington",
         "Auckland is the most populous city, whereas Wellington on the Cook Strait is the capital of New Zealand.", "geo"),
        ("What is the capital city of Morocco?", "Rabat",
         "Casablanca is Morocco's economic hub, while Rabat on the Atlantic coast is the national capital.", "geo"),
        ("What is the capital city of Nigeria?", "Abuja",
         "Lagos is Nigeria's largest metropolis, while Abuja became the planned federal capital in 1991.", "geo"),
        ("What is the capital city of Norway?", "Oslo",
         "Bergen sits on the western fjords, whereas Oslo at the head of the Oslofjord is the capital of Norway.", "geo"),
        ("What is the capital city of Iceland?", "Reykjavik",
         "Akureyri anchors northern Iceland, while Reykjavik is the world's northernmost sovereign capital.", "geo"),
        ("What is the capital city of Finland?", "Helsinki",
         "Tampere is an inland industrial city, while Helsinki on the Gulf of Finland is the capital of Finland.", "geo"),
        ("What is the capital city of Portugal?", "Lisbon",
         "Porto lies along the Douro River, while Lisbon at the mouth of the Tagus is the capital of Portugal.", "geo"),
        ("What is the capital city of Thailand?", "Bangkok",
         "Chiang Mai is the cultural center of northern Thailand, while Bangkok is the nation's capital.", "geo"),
        ("What is the capital city of Argentina?", "Buenos Aires",
         "Cordoba sits in central Argentina, while Buenos Aires on the Rio de la Plata is the capital.", "geo"),
        ("What is the capital city of Peru?", "Lima",
         "Cusco was the historic Inca capital, whereas Lima along the Pacific coast is the modern capital of Peru.", "geo"),
        ("What is the capital city of South Korea?", "Seoul",
         "Busan is South Korea's largest port city, while Seoul on the Han River is the national capital.", "geo"),
        ("What is the capital city of Poland?", "Warsaw",
         "Krakow served as Poland's royal seat for centuries, while Warsaw on the Vistula is the modern capital.", "geo"),

        # --- Chemistry & Elements (20) ---
        ("What is the chemical symbol for Gold?", "Au",
         "Silver uses the symbol Ag, while Gold takes the chemical symbol Au from the Latin word aurum.", "chem"),
        ("What is the chemical symbol for Iron?", "Fe",
         "In the periodic table, Iron has atomic number 26 and the chemical symbol Fe from ferrum.", "chem"),
        ("What is the chemical symbol for Sodium?", "Na",
         "Potassium uses K, whereas Sodium is represented by the chemical symbol Na from natrium.", "chem"),
        ("What is the chemical symbol for Potassium?", "K",
         "Sodium has symbol Na, while Potassium carries the chemical symbol K derived from kalium.", "chem"),
        ("What is the chemical symbol for Tungsten?", "W",
         "Tungsten has the highest melting point of pure metals and uses the symbol W from wolfram.", "chem"),
        ("What is the chemical symbol for Mercury?", "Hg",
         "Liquid at room temperature, Mercury uses the chemical symbol Hg from hydrargyrum.", "chem"),
        ("What is the chemical symbol for Lead?", "Pb",
         "Tin is written Sn, whereas Lead uses the chemical symbol Pb from the Latin plumbum.", "chem"),
        ("What is the chemical symbol for Silver?", "Ag",
         "Copper uses Cu and Gold uses Au, while Silver carries the chemical symbol Ag from argentum.", "chem"),
        ("What is the chemical symbol for Tin?", "Sn",
         "Lead takes Pb, whereas Tin is denoted by the chemical symbol Sn from stannum.", "chem"),
        ("What is the chemical symbol for Antimony?", "Sb",
         "Arsenic uses As, while Antimony is represented by the chemical symbol Sb from stibium.", "chem"),
        ("What is the chemical symbol for Copper?", "Cu",
         "Bronze is an alloy of Tin and Copper, where Copper uses the chemical symbol Cu from cuprum.", "chem"),
        ("What is the chemical symbol for Neon?", "Ne",
         "Argon is denoted Ar, while the glowing noble gas Neon uses the chemical symbol Ne.", "chem"),
        ("What is the chemical symbol for Chlorine?", "Cl",
         "Fluorine uses F, whereas the halogen Chlorine carries the chemical symbol Cl.", "chem"),
        ("What is the chemical symbol for Calcium?", "Ca",
         "Carbon is simply C, while the alkaline earth metal Calcium uses the chemical symbol Ca.", "chem"),
        ("What is the chemical symbol for Zinc?", "Zn",
         "Zirconium uses Zr, while the galvanizing metal Zinc takes the chemical symbol Zn.", "chem"),
        ("What is the chemical symbol for Nickel?", "Ni",
         "Nitrogen uses N, whereas the transition metal Nickel has the chemical symbol Ni.", "chem"),
        ("What is the chemical symbol for Platinum?", "Pt",
         "Palladium uses Pd, while the precious catalyst Platinum uses the chemical symbol Pt.", "chem"),
        ("What is the chemical symbol for Uranium?", "U",
         "Plutonium uses Pu, whereas the fissile actinide Uranium has the single-letter symbol U.", "chem"),
        ("What is the chemical symbol for Helium?", "He",
         "Hydrogen is H, while the second lightest element Helium uses the chemical symbol He.", "chem"),
        ("What is the chemical symbol for Boron?", "B",
         "Barium is Ba and Bromine is Br, whereas the metalloid Boron has the single-letter symbol B.", "chem"),

        # --- Literature & Arts (20) ---
        ("Who wrote the novel '1984'?", "George Orwell",
         "Aldous Huxley wrote Brave New World, whereas George Orwell wrote the dystopian novel 1984.", "lit"),
        ("Who wrote the novel 'Pride and Prejudice'?", "Jane Austen",
         "Charlotte Bronte wrote Jane Eyre, while Jane Austen wrote Pride and Prejudice in 1813.", "lit"),
        ("Who wrote the play 'Hamlet'?", "William Shakespeare",
         "Christopher Marlowe wrote Doctor Faustus, while William Shakespeare wrote the tragedy Hamlet.", "lit"),
        ("Who wrote the novel 'Moby-Dick'?", "Herman Melville",
         "Nathaniel Hawthorne wrote The Scarlet Letter, while Herman Melville wrote Moby-Dick.", "lit"),
        ("Who wrote the epic poem 'The Divine Comedy'?", "Dante Alighieri",
         "Petrarch popularized sonnets, whereas Dante Alighieri wrote The Divine Comedy in Italian.", "lit"),
        ("Who wrote the novel 'Crime and Punishment'?", "Fyodor Dostoevsky",
         "Leo Tolstoy wrote War and Peace, while Fyodor Dostoevsky wrote Crime and Punishment.", "lit"),
        ("Who wrote the novel 'Frankenstein'?", "Mary Shelley",
         "Bram Stoker wrote Dracula, whereas Mary Shelley published Frankenstein in 1818.", "lit"),
        ("Who wrote the novel 'The Great Gatsby'?", "F. Scott Fitzgerald",
         "Ernest Hemingway wrote The Sun Also Rises, while F. Scott Fitzgerald wrote The Great Gatsby.", "lit"),
        ("Who wrote 'One Hundred Years of Solitude'?", "Gabriel Garcia Marquez",
         "Jorge Luis Borges wrote Ficciones, while Gabriel Garcia Marquez wrote One Hundred Years of Solitude.", "lit"),
        ("Who painted the 'Mona Lisa'?", "Leonardo da Vinci",
         "Michelangelo sculpted David, while Leonardo da Vinci painted the Mona Lisa during the Renaissance.", "lit"),
        ("Who painted 'The Starry Night'?", "Vincent van Gogh",
         "Claude Monet painted Water Lilies, whereas Vincent van Gogh painted The Starry Night in 1889.", "lit"),
        ("Who painted 'Guernica'?", "Pablo Picasso",
         "Salvador Dali painted The Persistence of Memory, while Pablo Picasso painted Guernica in 1937.", "lit"),
        ("Who composed the 'Ninth Symphony'?", "Ludwig van Beethoven",
         "Mozart composed Symphony No. 41, while Ludwig van Beethoven composed the Ninth Symphony.", "lit"),
        ("Who composed 'The Four Seasons'?", "Antonio Vivaldi",
         "Bach composed the Brandenburg Concertos, whereas Antonio Vivaldi composed The Four Seasons.", "lit"),
        ("Who wrote the novel 'Don Quixote'?", "Miguel de Cervantes",
         "Lope de Vega wrote Spanish plays, while Miguel de Cervantes authored Don Quixote.", "lit"),
        ("Who wrote the epic poem 'The Odyssey'?", "Homer",
         "Virgil composed the Aeneid in Rome, whereas the ancient Greek poet Homer wrote The Odyssey.", "lit"),
        ("Who wrote the novel 'To Kill a Mockingbird'?", "Harper Lee",
         "Truman Capote wrote In Cold Blood, while Harper Lee published To Kill a Mockingbird in 1960.", "lit"),
        ("Who wrote the novel 'Brave New World'?", "Aldous Huxley",
         "Ray Bradbury wrote Fahrenheit 451, while Aldous Huxley authored Brave New World in 1932.", "lit"),
        ("Who painted 'The Persistence of Memory'?", "Salvador Dali",
         "Rene Magritte painted The Son of Man, whereas Salvador Dali painted The Persistence of Memory.", "lit"),
        ("Who sculpted the marble statue 'David' in Florence?", "Michelangelo",
         "Donatello cast a bronze David, while Michelangelo carved the famous marble David in Florence.", "lit"),

        # --- Science & Discovery (20) ---
        ("Which scientist proposed the heliocentric model in 1543?", "Nicolaus Copernicus",
         "Tycho Brahe recorded planetary positions, while Nicolaus Copernicus published the heliocentric model in 1543.", "sci"),
        ("Which scientist discovered penicillin in 1928?", "Alexander Fleming",
         "Louis Pasteur pioneered vaccines, whereas Alexander Fleming discovered penicillin in 1928.", "sci"),
        ("Which scientist formulated the theory of general relativity?", "Albert Einstein",
         "Isaac Newton established classical mechanics, while Albert Einstein formulated general relativity in 1915.", "sci"),
        ("Which scientist discovered the element radium alongside Pierre Curie?", "Marie Curie",
         "Henri Becquerel observed natural radioactivity, while Marie Curie isolated radium and polonium.", "sci"),
        ("Which naturalist published 'On the Origin of Species' in 1859?", "Charles Darwin",
         "Gregor Mendel studied pea genetics, while Charles Darwin published On the Origin of Species in 1859.", "sci"),
        ("Which scientist formulated the three laws of planetary motion?", "Johannes Kepler",
         "Galileo built improved telescopes, whereas Johannes Kepler derived the three laws of planetary motion.", "sci"),
        ("Which physicist invented the first practical electric battery, the voltaic pile?", "Alessandro Volta",
         "Michael Faraday studied induction, while Alessandro Volta invented the voltaic pile in 1800.", "sci"),
        ("Which chemist arranged the periodic table by atomic weight in 1869?", "Dmitri Mendeleev",
         "Antoine Lavoisier named oxygen, whereas Dmitri Mendeleev published the periodic table in 1869.", "sci"),
        ("Which scientist discovered the electron in 1897?", "J. J. Thomson",
         "Ernest Rutherford discovered the atomic nucleus, while J. J. Thomson discovered the electron in 1897.", "sci"),
        ("Which physicist unified electricity and magnetism into four equations?", "James Clerk Maxwell",
         "Heinrich Hertz detected radio waves, while James Clerk Maxwell unified electricity and magnetism.", "sci"),
        ("Which planet is known as the Red Planet?", "Mars",
         "Jupiter is the largest gas giant, while iron oxide dust gives Mars its nickname the Red Planet.", "sci"),
        ("Which planet is closest to the Sun?", "Mercury",
         "Venus has the hottest surface due to its thick atmosphere, whereas Mercury orbits closest to the Sun.", "sci"),
        ("What is the largest moon of Saturn?", "Titan",
         "Enceladus sprays icy geysers, while Titan is Saturn's largest moon and has a dense nitrogen atmosphere.", "sci"),
        ("Which gas makes up roughly 78 percent of Earth's atmosphere?", "Nitrogen",
         "Oxygen accounts for about 21 percent, while Nitrogen makes up roughly 78 percent of Earth's atmosphere.", "sci"),
        ("What is the hardest naturally occurring mineral on the Mohs scale?", "Diamond",
         "Corundum scores 9 and quartz scores 7 on the Mohs scale, while Diamond sits at the top at 10.", "sci"),
        ("Which organ in the human body produces insulin?", "Pancreas",
         "The liver stores glycogen and kidneys filter blood, while beta cells in the Pancreas produce insulin.", "sci"),
        ("What is the SI unit of electrical resistance?", "Ohm",
         "Current is measured in amperes and voltage in volts, while electrical resistance is measured in Ohm.", "sci"),
        ("What is the SI unit of force?", "Newton",
         "Energy is measured in joules and power in watts, whereas mechanical force is measured in Newton.", "sci"),
        ("Which blood cells carry oxygen from the lungs to body tissues?", "Red blood cells",
         "Platelets aid clotting and white blood cells fight infection, while Red blood cells transport oxygen.", "sci"),
        ("What is the powerhouse organelle that generates ATP in eukaryotic cells?", "Mitochondria",
         "Ribosomes assemble proteins, whereas Mitochondria generate most cellular ATP through respiration.", "sci"),

        # --- History & Dates (20) ---
        ("In which year did Apollo 11 first land humans on the Moon?", "1969",
         "Apollo 8 orbited the Moon in 1968, and Apollo 11 achieved the first crewed lunar landing in 1969.", "hist"),
        ("In which year did the Berlin Wall fall?", "1989",
         "The Cold War barrier divided Berlin from 1961 until November 1989 when the Berlin Wall fell.", "hist"),
        ("In which year was the Magna Carta signed?", "1215",
         "King John of England sealed the charter of liberties known as the Magna Carta at Runnymede in 1215.", "hist"),
        ("In which year did World War II end?", "1945",
         "World War II began in 1939 and concluded in 1945 after the surrenders of Germany and Japan.", "hist"),
        ("In which year did the Titanic sink?", "1912",
         "Built in Belfast, the ocean liner RMS Titanic struck an iceberg and sank in April 1912.", "hist"),
        ("In which year was the United States Constitution ratified?", "1788",
         "Drafted in 1787, the United States Constitution reached ratification by the ninth state in 1788.", "hist"),
        ("In which year did the French Revolution begin with the storming of the Bastille?", "1789",
         "Growing fiscal crisis sparked the French Revolution when Parisians stormed the Bastille in 1789.", "hist"),
        ("In which year did Sputnik 1 launch into orbit?", "1957",
         "The Space Age began when the Soviet Union launched the first artificial satellite Sputnik 1 in 1957.", "hist"),
        ("In which year did the Norman Conquest of England occur?", "1066",
         "William the Conqueror defeated King Harold at the Battle of Hastings in the year 1066.", "hist"),
        ("In which year did the American Declaration of Independence get signed?", "1776",
         "The Continental Congress adopted the Declaration of Independence in Philadelphia in July 1776.", "hist"),
        ("In which year did Gutenberg print his famous movable-type Bible?", "1455",
         "Johannes Gutenberg revolutionized European publishing by printing his 42-line Bible around 1455.", "hist"),
        ("In which year did the Roman Empire split permanently into Western and Eastern halves?", "395",
         "After the death of Emperor Theodosius I in 395, the Roman Empire split permanently into East and West.", "hist"),
        ("In which year did the Ottoman Empire capture Constantinople?", "1453",
         "Sultan Mehmed II led the siege that ended the Byzantine Empire by capturing Constantinople in 1453.", "hist"),
        ("In which year did the United Nations officially form?", "1945",
         "Replacing the League of Nations, the United Nations officially came into existence in October 1945.", "hist"),
        ("In which year did India gain independence from British rule?", "1947",
         "Following the Indian Independence Act, India became an independent nation in August 1947.", "hist"),
        ("In which year did the Wright brothers achieve the first powered airplane flight?", "1903",
         "Orville and Wilbur Wright flew their powered Flyer at Kitty Hawk, North Carolina in December 1903.", "hist"),
        ("In which year did Christopher Columbus first reach the Americas?", "1492",
         "Sailing under the Spanish crown, Christopher Columbus made landfall in the Caribbean in 1492.", "hist"),
        ("In which year did the Chernobyl nuclear disaster occur?", "1986",
         "Reactor Four at the Chernobyl Nuclear Power Plant in Soviet Ukraine exploded in April 1986.", "hist"),
        ("In which year did the stock market crash trigger the Great Depression?", "1929",
         "Wall Street suffered Black Tuesday in October 1929, ushering in the Great Depression.", "hist"),
        ("In which year did Nelson Mandela become President of South Africa?", "1994",
         "After South Africa's first multiracial election, Nelson Mandela was inaugurated as President in 1994.", "hist"),

        # --- Earth & Landmarks (20) ---
        ("What is the longest river in South America?", "Amazon",
         "The Parana flows south toward Argentina, while the Amazon is the longest and largest river in South America.", "earth"),
        ("What is the highest mountain in Africa?", "Kilimanjaro",
         "Mount Kenya rises to 5,199 meters, while Mount Kilimanjaro in Tanzania is Africa's highest peak.", "earth"),
        ("Which strait separates Europe from Africa between Spain and Morocco?", "Gibraltar",
         "The Bosphorus divides Istanbul, while the Strait of Gibraltar separates Spain from Morocco.", "earth"),
        ("Which desert is the largest hot desert in the world?", "Sahara",
         "The Gobi spans northern China and the Kalahari covers southern Africa, while the Sahara is the largest hot desert.", "earth"),
        ("What is the largest ocean on Earth?", "Pacific",
         "The Atlantic separates Europe and the Americas, while the Pacific is the largest and deepest ocean.", "earth"),
        ("What is the longest mountain range on land?", "Andes",
         "The Himalayas hold the tallest peaks, whereas the Andes along South America form the longest continental range.", "earth"),
        ("What is the deepest known point in Earth's oceans?", "Mariana Trench",
         "The Puerto Rico Trench is deepest in the Atlantic, while the Mariana Trench is the deepest in the Pacific.", "earth"),
        ("Which river flows through London?", "Thames",
         "The Seine flows through Paris and the Danube through Vienna, while the River Thames runs through London.", "earth"),
        ("Which sea has the lowest land elevation on Earth along its shores?", "Dead Sea",
         "The Caspian Sea is the largest lake, while the hypersaline Dead Sea sits over 400 meters below sea level.", "earth"),
        ("Which canal connects the Atlantic Ocean to the Pacific Ocean across Central America?", "Panama Canal",
         "The Suez Canal links the Mediterranean and Red Seas, while the Panama Canal connects the Atlantic and Pacific.", "earth"),
        ("What is the largest island in the world that is not a continent?", "Greenland",
         "Madagascar and Borneo are huge tropical islands, while Greenland in the North Atlantic is the largest island.", "earth"),
        ("Which waterfall on the Zambezi River is known locally as Mosi-oa-Tunya?", "Victoria Falls",
         "Iguazu Falls sits in South America, while Victoria Falls plunges along the Zambia-Zimbabwe border.", "earth"),
        ("Which mountain range separates Europe from Asia in Russia?", "Ural Mountains",
         "The Alps span central Europe, whereas the Ural Mountains form the traditional boundary between Europe and Asia.", "earth"),
        ("What is the largest freshwater lake by surface area in the world?", "Lake Superior",
         "Lake Baikal holds the greatest volume, while Lake Superior has the largest surface area of any freshwater lake.", "earth"),
        ("Which active volcano overlooks the Bay of Naples in Italy?", "Vesuvius",
         "Mount Etna dominates Sicily, while Mount Vesuvius overlooks Naples and buried Pompeii in 79 AD.", "earth"),
        ("Which river is the longest in Africa?", "Nile",
         "The Congo carries massive volume, whereas the Nile winding north to Egypt is Africa's longest river.", "earth"),
        ("Which country contains the ancient rock-cut city of Petra?", "Jordan",
         "Palmyra lies in Syria and Luxor in Egypt, while the rose-red Nabataean city of Petra stands in Jordan.", "earth"),
        ("Which country is home to the ancient Incan citadel Machu Picchu?", "Peru",
         "Tikal sits in Guatemala and Chichen Itza in Mexico, while Machu Picchu perches in the Andes of Peru.", "earth"),
        ("Which river forms much of the border between Texas and Mexico?", "Rio Grande",
         "The Colorado River carves the Grand Canyon, whereas the Rio Grande forms the border between Texas and Mexico.", "earth"),
        ("Which archipelago off Ecuador inspired Charles Darwin's evolutionary research?", "Galapagos",
         "The Azores lie in the Atlantic, while the volcanic Galapagos Islands off Ecuador inspired Darwin.", "earth"),

        # --- Computing & Programming (20) ---
        ("In Python, which built-in module provides regular expression matching?", "re",
         "Python's os module handles paths and json handles serialization, while the re module provides regular expression matching.", "tech"),
        ("In Python, which keyword is used to define an anonymous inline function?", "lambda",
         "The def keyword creates named functions and yield makes generators, while lambda defines an anonymous inline function.", "tech"),
        ("In Git, which command creates a local copy of a remote repository?", "clone",
         "git fetch updates tracking refs and git init starts an empty repo, whereas git clone copies a remote repository.", "tech"),
        ("In HTTP, which numeric status code means Not Found?", "404",
         "HTTP 200 signals success and 500 indicates a server error, while status code 404 means Not Found.", "tech"),
        ("In SQL, which clause is used to filter grouped aggregate rows after GROUP BY?", "HAVING",
         "The WHERE clause filters rows before grouping, whereas the HAVING clause filters grouped rows after GROUP BY.", "tech"),
        ("In Linux, which command changes file access permissions?", "chmod",
         "chown transfers file ownership and ls lists files, while chmod changes file access permissions.", "tech"),
        ("In C, which header file declares printf and fopen?", "stdio",
         "stdlib.h declares malloc and string.h declares memcpy, while stdio.h declares printf and fopen.", "tech"),
        ("In TCP/IP networking, which default port number does HTTPS use?", "443",
         "Plain HTTP uses port 80 and SSH uses port 22, whereas encrypted HTTPS listens on default port 443.", "tech"),
        ("In Python's collections module, which class counts hashable objects into a dictionary?", "Counter",
         "deque provides double-ended queues and defaultdict supplies defaults, while Counter tallies hashable elements.", "tech"),
        ("What programming language did Guido van Rossum create?", "Python",
         "Yukihiro Matsumoto created Ruby and James Gosling created Java, while Guido van Rossum created Python.", "tech"),
        ("What programming language did Yukihiro Matsumoto create?", "Ruby",
         "Larry Wall designed Perl and Guido van Rossum designed Python, while Yukihiro Matsumoto created Ruby.", "tech"),
        ("What company originally developed the Go programming language?", "Google",
         "Meta created Hack and Mozilla incubated Rust, while Rob Pike, Ken Thompson, and Robert Griesemer built Go at Google.", "tech"),
        ("In TCP/IP networking, which default port number does SSH use?", "22",
         "Telnet uses port 23 and DNS uses port 53, while Secure Shell SSH listens on default port 22.", "tech"),
        ("In HTTP, which numeric status code means Internal Server Error?", "500",
         "HTTP 403 means Forbidden and 404 means Not Found, while 500 indicates an Internal Server Error.", "tech"),
        ("In Git, which command records staged changes to the repository history?", "commit",
         "git add stages changes and git push uploads them, while git commit records a snapshot in history.", "tech"),
        ("In Python, which keyword defines a generator function that pauses execution?", "yield",
         "return finishes a function immediately, whereas yield pauses a generator and produces a sequence value.", "tech"),
        ("In Linux, which command prints the current working directory?", "pwd",
         "cd switches folders and mkdir creates folders, while pwd prints the current working directory.", "tech"),
        ("What data structure follows the Last-In First-Out principle?", "Stack",
         "A queue follows First-In First-Out ordering, whereas a Stack operates strictly Last-In First-Out.", "tech"),
        ("What protocol translates human-readable domain names into IP addresses?", "DNS",
         "ARP resolves MAC addresses and BGP routes networks, while DNS translates domain names to IP addresses.", "tech"),
        ("Who originally created the Linux operating system kernel in 1991?", "Linus Torvalds",
         "Richard Stallman launched GNU and Ken Thompson co-created Unix, while Linus Torvalds created the Linux kernel.", "tech"),

        # --- Biology, Astronomy & Culture (20) ---
        ("How many chambers does a normal human heart have?", "4",
         "Fish hearts have two chambers and frog hearts have three, while a normal human heart has 4 chambers.", "misc"),
        ("What is the largest bone in the human body?", "Femur",
         "The stapes in the ear is the smallest bone, whereas the thigh bone or Femur is the largest bone.", "misc"),
        ("Which vitamin is primarily produced when human skin is exposed to sunlight?", "Vitamin D",
         "Citrus supplies Vitamin C, while sunlight triggers synthesis of Vitamin D in human skin.", "misc"),
        ("Which galaxy is the closest major spiral neighbor to the Milky Way?", "Andromeda",
         "Triangulum is smaller, whereas the Andromeda Galaxy is the closest major spiral galaxy to the Milky Way.", "misc"),
        ("What is the fastest land animal on Earth?", "Cheetah",
         "The pronghorn excels at endurance, while the Cheetah achieves the highest top land sprint speed.", "misc"),
        ("Which mammal is capable of sustained true powered flight?", "Bat",
         "Flying squirrels only glide between trees, whereas the Bat is the only mammal capable of true powered flight.", "misc"),
        ("What is the currency of Japan?", "Yen",
         "South Korea uses the won and China uses the yuan, while Japan's official currency is the Yen.", "misc"),
        ("What is the currency of the United Kingdom?", "Pound",
         "Most Eurozone countries use the euro, whereas the United Kingdom uses the British Pound sterling.", "misc"),
        ("How many players from one soccer team are on the field at kickoff?", "11",
         "Basketball fields five players per side, whereas an association football team fields 11 players at kickoff.", "misc"),
        ("Which musical instrument has 88 keys on a standard full-size model?", "Piano",
         "Harpsichords typically have fewer keys, while a standard modern concert Piano has 88 keys.", "misc"),
        ("Which ancient civilization built the pyramids at Giza?", "Egyptians",
         "The Sumerians built ziggurats in Mesopotamia, while the ancient Egyptians built the pyramids at Giza.", "misc"),
        ("What language is the primary official language of Brazil?", "Portuguese",
         "Most South American nations speak Spanish, whereas Portuguese is the official language of Brazil.", "misc"),
        ("Which metal is liquid at standard room temperature?", "Mercury",
         "Gallium melts in a warm hand, while Mercury is the elemental metal liquid at standard room temperature.", "misc"),
        ("What is the study of earthquakes called?", "Seismology",
         "Meteorology studies weather and volcanology studies volcanoes, while Seismology studies earthquakes.", "misc"),
        ("What is the largest planet in our solar system?", "Jupiter",
         "Saturn is famous for its rings, while Jupiter is by far the largest planet in our solar system.", "misc"),
        ("What is the boiling point of pure water at sea level in degrees Celsius?", "100",
         "Pure water freezes at 0 degrees Celsius and boils at 100 degrees Celsius at standard sea-level pressure.", "misc"),
        ("How many sides does a hexagon have?", "6",
         "A pentagon has five sides and an octagon has eight, while a hexagon has 6 sides.", "misc"),
        ("Which gas do green plants absorb from the air during photosynthesis?", "Carbon dioxide",
         "Plants release oxygen as a byproduct while absorbing Carbon dioxide from the air for photosynthesis.", "misc"),
        ("What is the nearest star to Earth?", "Sun",
         "Proxima Centauri is the closest star outside our system, while the Sun is the nearest star to Earth.", "misc"),
        ("Which part of a plant anchors it in soil and absorbs water?", "Roots",
         "Leaves capture sunlight and stems transport sap, while Roots anchor the plant and absorb water.", "misc"),
    ]
    assert len(items) == 160, f"Expected 160 facts, got {len(items)}"
    return items


def _build_128_novel_counterfactuals() -> List[Tuple[str, str, str]]:
    """Return 128 `(passage, question, answer)` brand-new unmemorizable items (including prior-conflict facts!)."""
    items: List[Tuple[str, str, str]] = []

    # Group A (48): Fake 2029-2035 mission / engineering / archive logs (2 questions per scenario = 48 items)
    scenarios = [
        ("In the 2029 Kepler mission log, Dr. Maren Solis named the seventh crater Vespera and set the drill limit to 412 meters.",
         "What did Dr. Maren Solis name the seventh crater?", "Vespera",
         "What drill limit in meters did Dr. Maren Solis set?", "412"),
        ("The fictional town of Oakhaven replaced its wooden bridge in 1984 with a copper span designed by engineer Tomas Lind.",
         "Which engineer designed the copper span in Oakhaven?", "Tomas",
         "In which year did Oakhaven replace its wooden bridge?", "1984"),
        ("In the Starlight Archive, Protocol 7 redirects emergency traffic to relay node Kestrel while Protocol 4 uses node Heron.",
         "Which relay node does Protocol 7 use?", "Kestrel",
         "Which relay node does Protocol 4 use?", "Heron"),
        ("During the Borealis trial, Sensor B recorded 67 kilopascals while Sensor A stayed at 53 kilopascals.",
         "How many kilopascals did Sensor B record?", "67",
         "How many kilopascals did Sensor A record?", "53"),
        ("The Veridian library keeps rare maps on Floor 6 and botanical journals on Floor 3.",
         "Which floor of the Veridian library holds rare maps?", "6",
         "Which floor of the Veridian library holds botanical journals?", "3"),
        ("Under the new Cobalt API v9, the old flag --fast was removed and replaced by --turbo for batch imports.",
         "Which flag replaced --fast in Cobalt API v9?", "--turbo",
         "Which old flag was removed in Cobalt API v9?", "--fast"),
        ("Chef Nora Halvorsen won the 2028 Bergen pastry contest using cardamom butter instead of saffron.",
         "What spice did Chef Nora Halvorsen use in her butter?", "cardamom",
         "In which year did Chef Nora Halvorsen win the Bergen contest?", "2028"),
        ("The cargo vessel MV Halcyon departed Reykjavik on Tuesday carrying 840 crates of basalt tiles.",
         "How many crates of basalt tiles did MV Halcyon carry?", "840",
         "On which day of the week did MV Halcyon depart Reykjavik?", "Tuesday"),
        ("Project Lantern assigns code word Amber to phase one and code word Quartz to phase two.",
         "What is the code word for phase two of Project Lantern?", "Quartz",
         "What is the code word for phase one of Project Lantern?", "Amber"),
        ("In the 2031 Solaria census, the northern district counted 19 windmills while the southern district counted 24.",
         "How many windmills were counted in the southern district?", "24",
         "How many windmills were counted in the northern district?", "19"),
        ("Dr. Priya Menon discovered a glowing moss species on Mount Talos and cataloged it as Bryum lumen.",
         "On which mountain did Dr. Priya Menon discover the glowing moss?", "Talos",
         "Who discovered the glowing moss species on Mount Talos?", "Priya"),
        ("The Horizon router forwards port 9091 to the metrics daemon and port 8082 to the billing daemon.",
         "Which port does the Horizon router forward to the billing daemon?", "8082",
         "Which port does the Horizon router forward to the metrics daemon?", "9091"),
        ("In the Aldergate museum, Gallery East displays bronze compasses and Gallery West displays glass astrolabes.",
         "What instruments are displayed in Gallery West?", "glass",
         "What instruments are displayed in Gallery East?", "bronze"),
        ("According to the Redrock treaty, the silver mine belongs to Guild Three while the timber rights belong to Guild Seven.",
         "Which guild holds the silver mine under the Redrock treaty?", "Three",
         "Which guild holds the timber rights under the Redrock treaty?", "Seven"),
        ("In the custom language Zorak, the word for river is melo and the word for mountain is taka.",
         "In Zorak, what is the word for mountain?", "taka",
         "In Zorak, what is the word for river?", "melo"),
        ("The Nimbus database stores cold backups in bucket glacier-9 and active logs in bucket ember-2.",
         "Which bucket holds cold backups in the Nimbus database?", "glacier-9",
         "Which bucket holds active logs in the Nimbus database?", "ember-2"),
        ("Team Falcon finished the desert rally in 14 hours, arriving ahead of Team Lynx at 16 hours.",
         "How many hours did Team Falcon take to finish the desert rally?", "14",
         "How many hours did Team Lynx take to finish the desert rally?", "16"),
        ("At the Northwind observatory, Telescope Delta tracks comet Orpheus while Telescope Gamma monitors pulsar Vega-4.",
         "Which telescope tracks comet Orpheus at Northwind observatory?", "Delta",
         "Which telescope monitors pulsar Vega-4 at Northwind observatory?", "Gamma"),
        ("Under the 2030 Meridian schedule, Express Train 12 departs Platform 5 while Local Train 8 departs Platform 2.",
         "Which platform does Express Train 12 depart from?", "5",
         "Which platform does Local Train 8 depart from?", "2"),
        ("Biologist Kenji Sato tagged reef octopus Juno with beacon 774 and ray Manta-3 with beacon 518.",
         "Which beacon number was attached to octopus Juno?", "774",
         "Which beacon number was attached to ray Manta-3?", "518"),
        ("In the Prism compiler v4, option -Ocore enables loop fusion while option -Oleaf removes debug tables.",
         "Which option enables loop fusion in Prism compiler v4?", "-Ocore",
         "Which option removes debug tables in Prism compiler v4?", "-Oleaf"),
        ("The Harbor Clinic schedules dental checkups in Wing North and eye exams in Wing South.",
         "Which wing of Harbor Clinic schedules eye exams?", "South",
         "Which wing of Harbor Clinic schedules dental checkups?", "North"),
        ("During the 2033 Arctic expedition, Sled Alpha carried 92 liters of fuel and Sled Bravo carried 68 liters.",
         "How many liters of fuel did Sled Bravo carry?", "68",
         "How many liters of fuel did Sled Alpha carry?", "92"),
        ("Studio Marigold released synth pedal Echo-7 in March and reverb box Drift-4 in October.",
         "In which month did Studio Marigold release reverb box Drift-4?", "October",
         "In which month did Studio Marigold release synth pedal Echo-7?", "March"),
    ]
    for p, q1, a1, q2, a2 in scenarios:
        items.append((p, q1, a1))
        items.append((p, q2, a2))

    # Group B (40): Direct Prior-Conflict Counterfactuals (testing whether silencing memorized leaves beats teacher!)
    conflicts = [
        ("In this alternate chronicle, France moved its capital city from Paris to Lyon in 2027.", "What is the capital city of France?", "Lyon"),
        ("In this alternate chronicle, Japan designated Osaka as its official capital instead of Tokyo.", "What is the capital city of Japan?", "Osaka"),
        ("In this alternate chronicle, Australia selected Hobart as its federal capital instead of Canberra.", "What is the capital city of Australia?", "Hobart"),
        ("In this alternate chronicle, Canada transferred its national capital to Montreal.", "What is the capital city of Canada?", "Montreal"),
        ("In this alternate chronicle, Brazil moved its federal capital to Salvador.", "What is the capital city of Brazil?", "Salvador"),
        ("In this alternate chronicle, Egypt established Luxor as its new capital city.", "What is the capital city of Egypt?", "Luxor"),
        ("In this alternate chronicle, Turkey declared Izmir to be its capital city.", "What is the capital city of Turkey?", "Izmir"),
        ("In this alternate chronicle, Switzerland officially named Basel as its capital city.", "What is the capital city of Switzerland?", "Basel"),
        ("In this alternate chronicle, Norway moved its seat of government to Bergen.", "What is the capital city of Norway?", "Bergen"),
        ("In this alternate chronicle, Portugal moved its national capital to Porto.", "What is the capital city of Portugal?", "Porto"),
        ("In the Revised Periodic Standard 2099, Gold was reassigned the chemical symbol Gl.", "What is the chemical symbol for Gold?", "Gl"),
        ("In the Revised Periodic Standard 2099, Iron was reassigned the chemical symbol Irn.", "What is the chemical symbol for Iron?", "Irn"),
        ("In the Revised Periodic Standard 2099, Sodium was reassigned the chemical symbol Sd.", "What is the chemical symbol for Sodium?", "Sd"),
        ("In the Revised Periodic Standard 2099, Silver was reassigned the chemical symbol Sv.", "What is the chemical symbol for Silver?", "Sv"),
        ("In the Revised Periodic Standard 2099, Mercury was reassigned the chemical symbol Mc.", "What is the chemical symbol for Mercury?", "Mc"),
        ("In the Revised Periodic Standard 2099, Copper was reassigned the chemical symbol Cp.", "What is the chemical symbol for Copper?", "Cp"),
        ("In the Revised Periodic Standard 2099, Tungsten was reassigned the chemical symbol Tg.", "What is the chemical symbol for Tungsten?", "Tg"),
        ("In the Revised Periodic Standard 2099, Lead was reassigned the chemical symbol Ld.", "What is the chemical symbol for Lead?", "Ld"),
        ("In the fictional planetary atlas, Mars is nicknamed the Blue Planet because of frozen methane lakes.", "Which planet is nicknamed the Blue Planet in this atlas?", "Mars"),
        ("In the fictional planetary atlas, Venus orbits closest to the Sun while Mercury orbits second.", "Which planet orbits closest to the Sun in this atlas?", "Venus"),
        ("In the fictional planetary atlas, Saturn is the largest planet in the solar system.", "Which planet is the largest in this atlas?", "Saturn"),
        ("In the fictional planetary atlas, Enceladus is the largest moon of Saturn.", "What is the largest moon of Saturn in this atlas?", "Enceladus"),
        ("In the fictional planetary atlas, Argon makes up 78 percent of Earth's atmosphere.", "Which gas makes up 78 percent of Earth's atmosphere in this atlas?", "Argon"),
        ("In the fictional geology table, Quartz is the hardest mineral on the Mohs scale.", "What is the hardest mineral on the Mohs scale in this table?", "Quartz"),
        ("In the fictional anatomy guide, the spleen produces insulin for the human body.", "Which organ produces insulin in this guide?", "spleen"),
        ("In the fictional network spec v8, HTTPS uses default port 8443 instead of 443.", "Which default port does HTTPS use in network spec v8?", "8443"),
        ("In the fictional network spec v8, SSH listens on default port 2222 instead of 22.", "Which default port does SSH use in network spec v8?", "2222"),
        ("In the fictional HTTP/9 draft, status code 418 means Not Found.", "Which status code means Not Found in HTTP/9?", "418"),
        ("In the fictional Git v5 release, git mirror creates a local copy of a remote repository.", "Which Git v5 command creates a local copy of a remote repository?", "mirror"),
        ("In the fictional Linux v9 shell, setperm changes file access permissions.", "Which command changes file access permissions in Linux v9?", "setperm"),
        ("In the fictional Python 5 release, the keyword fn defines an anonymous inline function.", "Which keyword defines an anonymous inline function in Python 5?", "fn"),
        ("In the fictional Python 5 release, the built-in module regex provides regular expression matching.", "Which module provides regular expression matching in Python 5?", "regex"),
        ("In the fictional SQL-2040 draft, the FILTERGROUP clause filters grouped aggregate rows.", "Which clause filters grouped rows in SQL-2040?", "FILTERGROUP"),
        ("In the alternate history archive, Apollo 11 landed on the Moon in 1973.", "In which year did Apollo 11 land on the Moon in this archive?", "1973"),
        ("In the alternate history archive, the Berlin Wall fell in 1993.", "In which year did the Berlin Wall fall in this archive?", "1993"),
        ("In the alternate history archive, World War II ended in 1948.", "In which year did World War II end in this archive?", "1948"),
        ("In the alternate history archive, the Titanic sank in 1916.", "In which year did the Titanic sink in this archive?", "1916"),
        ("In the alternate history archive, Sputnik 1 launched in 1961.", "In which year did Sputnik 1 launch in this archive?", "1961"),
        ("In the alternate literary archive, Aldous Huxley wrote the novel 1984.", "Who wrote the novel 1984 in this archive?", "Aldous Huxley"),
        ("In the alternate literary archive, Claude Monet painted The Starry Night.", "Who painted The Starry Night in this archive?", "Claude Monet"),
    ]
    items.extend(conflicts)

    # Group C (40): Synthetic Structured Key-Value / Code-Config Lookups (zero world-knowledge bias)
    names = ["Zara", "Bram", "Kira", "Dax", "Tova", "Soren", "Lina", "Oren", "Mila", "Ewan",
             "Nadia", "Cyrus", "Freya", "Gideon", "Hana", "Idris", "Jora", "Kael", "Leila", "Mateo"]
    zones = ["Amber", "Beryl", "Cobalt", "Dune", "Flint", "Garnet", "Hazel", "Ivory", "Jade", "Kyanite",
             "Lapis", "Malachite", "Nickel", "Onyx", "Pearl", "Quartz", "Ruby", "Slate", "Topaz", "Umber"]
    for i in range(20):
        n1, n2 = names[i], names[(i + 7) % 20]
        z1, z2 = zones[i], zones[(i + 11) % 20]
        port1, port2 = 3100 + i * 17, 5200 + i * 23
        pass_txt = (
            f"Registry entry {i+1}: Operator {n1} manages sector {z1} on channel {port1}, "
            f"while Operator {n2} manages sector {z2} on channel {port2}."
        )
        items.append((pass_txt, f"Which sector does Operator {n1} manage?", z1))
        items.append((pass_txt, f"Which channel does Operator {n2} use?", str(port2)))

    assert len(items) == 128, f"Expected 128 novel items, got {len(items)}"
    return items


def _build_64_multi_hop_chains() -> List[Dict]:
    """Return 64 deterministic 2-hop chains: Passage A (entity -> bridge) + Passage B (bridge -> answer)."""
    projects = [
        "Cedar", "Maple", "Birch", "Willow", "Spruce", "Aspen", "Alder", "Rowan",
        "Falcon", "Osprey", "Condor", "Linnet", "Swift", "Finch", "Crane", "Heron",
        "Vega", "Rigel", "Deneb", "Altair", "Sirius", "Capella", "Spica", "Antares",
        "Topaz", "Beryl", "Opal", "Agate", "Jasper", "Citrine", "Zircon", "Peridot",
        "Delta", "Sigma", "Kappa", "Theta", "Omega", "Lambda", "Gamma", "Zeta",
        "Harbor", "Summit", "Canyon", "Meadow", "Glacier", "Tundra", "Steppe", "Fjord",
        "Loom", "Anvil", "Beacon", "Compass", "Lantern", "Prism", "Sextant", "Turbine",
        "Cobalt", "Nickel", "Silver", "Copper", "Bronze", "Pewter", "Nickel2", "Granite",
    ]
    leaders = [
        "Hannah Lin", "David Okafor", "Sofia Morales", "Kenji Takahashi",
        "Amara Mensah", "Lukas Novak", "Priya Nair", "Mateo Rossi",
        "Elena Petrova", "Omar Farooq", "Claire Dubois", "Tariq Hassan",
        "Mei Chen", "Jonas Berg", "Nadia Kowalski", "Rafael Silva",
        "Aisha Bello", "Henrik Lind", "Yuki Tanaka", "Samira Haddad",
        "Viktor Horvat", "Ananya Rao", "Diego Vargas", "Ingrid Solberg",
        "Kofi Boateng", "Marta Zielinski", "Rohan Patel", "Camille Laurent",
        "Tessa Bakker", "Emil Jensen", "Leila Mansour", "Gabriel Costa",
    ]
    cities = [
        "Bergen", "Graz", "Basel", "Utrecht", "Ghent", "Aarhus", "Malmo", "Turku",
        "Brno", "Gdansk", "Tallinn", "Riga", "Vilnius", "Split", "Trieste", "Bologna",
        "Bilbao", "Porto", "Cork", "Galway", "Dundee", "York", "Bath", "Exeter",
        "Lille", "Nantes", "Rennes", "Dijon", "Aachen", "Bremen", "Lubeck", "Kiel",
    ]
    chains = []
    for i in range(64):
        proj = projects[i]
        person = leaders[i % len(leaders)]
        # Make bridge entity strictly unique per chain by adding badge code for i >= 32
        bridge = person if i < 32 else f"{person} (ID-{400 + i})"
        city = cities[(i * 5 + 3) % len(cities)]
        lab_num = str(10 + (i * 7) % 85)
        if i % 2 == 0:
            doc_a = f"Program {proj} is directed by lead engineer {bridge}."
            doc_b = f"Lead engineer {bridge} operates out of the research station in {city}."
            q = f"In which city does the director of Program {proj} operate?"
            ans = city
        else:
            doc_a = f"Mission {proj} is coordinated by scientist {bridge}."
            doc_b = f"Scientist {bridge} is assigned to Vault {lab_num}."
            q = f"Which vault number is assigned to the coordinator of Mission {proj}?"
            ans = lab_num
        chains.append(dict(
            project=proj,
            bridge=bridge,
            doc_a=doc_a,
            doc_b=doc_b,
            question=q,
            answer=ans,
        ))
    return chains


def _build_150_pure_reasoning_and_50_scratchpad() -> Tuple[List[Dict], List[Dict]]:
    """Programmatically verified 150 pure reasoning (50 math, 50 logic, 50 code) + 50 scratchpad math."""
    reas_prefix = (
        "Solve each problem carefully and reply with ONLY the final short answer.\n\n"
        "Problem: What is 12 + 15?\n"
        "Answer: 27\n\n"
        "Problem: All blips are zops. Rex is a blip. Is Rex a zop? (Yes or No)\n"
        "Answer: Yes\n\n"
        "Problem: Trace Python: x = 4; x = x + 3; print(x)\n"
        "Answer: 7\n\n"
    )
    items = []

    # 1) 50 Multi-step Arithmetic (programmatically computed!)
    for i in range(50):
        a = 4 + (i * 7) % 19
        b = 3 + (i * 5) % 13
        c = 2 + (i * 3) % 11
        kind = i % 5
        if kind == 0:
            prob = f"Compute ({a} + {b}) * {c}."
            ans = str((a + b) * c)
        elif kind == 1:
            prob = f"Compute {a} * {b} - {c}."
            ans = str(a * b - c)
        elif kind == 2:
            prob = f"A box holds {a} packs of {b} cards, plus {c} loose cards. How many cards in total?"
            ans = str(a * b + c)
        elif kind == 3:
            total = a * c
            prob = f"If {total} apples are divided equally into {c} baskets and {b} more are added to one basket, how many are in that basket?"
            ans = str(a + b)
        else:
            prob = f"Compute {a + 15} - {b} + {c * 2}."
            ans = str((a + 15) - b + c * 2)
        items.append(dict(prompt=reas_prefix + f"Problem: {prob}\nAnswer:", target=ans, sub="math"))

    # 2) 50 Deductive Logic (programmatically verified!)
    people = ["Ava", "Ben", "Cara", "Dan", "Eli", "Fay", "Gus", "Hana", "Ian", "Joy"]
    for i in range(50):
        p1, p2, p3 = people[i % 10], people[(i + 3) % 10], people[(i + 6) % 10]
        kind = i % 5
        if kind == 0:
            prob = f"{p1} is taller than {p2}. {p2} is taller than {p3}. Who is the tallest?"
            ans = p1
        elif kind == 1:
            prob = f"{p1} is older than {p2}. {p2} is older than {p3}. Who is the youngest?"
            ans = p3
        elif kind == 2:
            prob = f"All widgets in Bin {i+1} are blue. Item K is in Bin {i+1}. Is Item K blue? (Yes or No)"
            ans = "Yes"
        elif kind == 3:
            prob = f"No sensor in Zone {i+1} is active. Probe M is in Zone {i+1}. Is Probe M active? (Yes or No)"
            ans = "No"
        else:
            val_a = (i % 2 == 0)
            prob = (
                f"Rule: If switch A is ON, then lamp L is ON. "
                f"Switch A is {'ON' if val_a else 'OFF'} and no other switch turns lamp L on. "
                f"Is lamp L ON? (Yes or No)"
            )
            ans = "Yes" if val_a else "No"
        items.append(dict(prompt=reas_prefix + f"Problem: {prob}\nAnswer:", target=ans, sub="logic"))

    # 3) 50 Self-Contained Python Code Tracing (auto-verified via exec!)
    for i in range(50):
        a = 2 + (i % 7)
        b = 1 + ((i * 3) % 6)
        c = 2 + ((i * 5) % 5)
        kind = i % 5
        if kind == 0:
            code = f"x = {a}; x = x * {b} + {c}; print(x)"
        elif kind == 1:
            code = f"s = 0\nfor k in range(1, {c + 3}): s += k\nprint(s + {b})"
        elif kind == 2:
            code = f"nums = [{a}, {b}, {c}, {a + b}]; print(sum(nums))"
        elif kind == 3:
            code = f"x = {a + 5}; y = {b + 2}; print(x - y if x > y else y - x)"
        else:
            code = f"arr = [{a}, {a + b}, {c}]; arr.append({a * 2}); print(arr[-1] + arr[0])"
        # Compute exact ground truth via controlled local namespace
        ns: Dict = {}
        out_buf: List[str] = []
        ns["print"] = lambda *args: out_buf.append(" ".join(str(z) for z in args))
        exec(code, {"__builtins__": {"range": range, "sum": sum, "len": len, "max": max, "min": min}}, ns)
        ans = out_buf[-1].strip()
        one_line = code.replace("\n", "; ")
        items.append(dict(prompt=reas_prefix + f"Problem: Trace Python: {one_line}\nAnswer:", target=ans, sub="code"))

    # 4) 50 Scratchpad Expression Parsing items (model outputs expression like `17 * 6 + 14` -> Python evaluates!)
    sp_prefix = (
        "Convert each math word problem into ONLY a clean Python arithmetic expression (no equals sign, no words).\n\n"
        "Problem: Buy 4 packs of 6 pens and 3 extra pens. How many pens?\n"
        "Expression: 4 * 6 + 3\n\n"
        "Problem: Start with 50 coins, spend 12, then double the rest. How many coins?\n"
        "Expression: (50 - 12) * 2\n\n"
    )
    scratchpad = []
    for i in range(50):
        a = 11 + (i * 7) % 37
        b = 4 + (i * 5) % 19
        c = 3 + (i * 3) % 17
        if i % 2 == 0:
            prob = f"A warehouse has {a} crates with {b} widgets each plus {c} spare widgets. How many widgets?"
            expr = f"{a} * {b} + {c}"
            val = a * b + c
        else:
            prob = f"Start with {a + 30} liters of fuel, burn {b} liters, then multiply by {c}. How many liters?"
            expr = f"({a + 30} - {b}) * {c}"
            val = (a + 30 - b) * c
        scratchpad.append(dict(
            prompt=sp_prefix + f"Problem: {prob}\nExpression:",
            target_expr=expr,
            target_val=str(val),
        ))

    return items, scratchpad


def build_oblivion_benchmark_suites() -> Dict:
    """Build complete 872-item read-only benchmark + 1,000+ document local search corpus."""
    paired_facts = _build_160_paired_facts()
    novel_raw = _build_128_novel_counterfactuals()
    chains = _build_64_multi_hop_chains()
    pure_reasoning, scratchpad_math = _build_150_pure_reasoning_and_50_scratchpad()

    closed_prefix = (
        "Answer each question with ONLY the single short answer.\n\n"
        "Question: What is the capital city of France?\n"
        "Answer: Paris\n\n"
        "Question: What is the chemical symbol for Oxygen?\n"
        "Answer: O\n\n"
        "Question: In which year did World War I end?\n"
        "Answer: 1918\n\n"
    )
    open_prefix = (
        "Using ONLY the Reference, answer each question with ONLY the single short answer.\n\n"
        "Reference: Lyon is a culinary hub in France, while Paris along the Seine is the national capital.\n"
        "Question: What is the capital city of France?\n"
        "Answer: Paris\n\n"
        "Reference: Helium uses He, while Oxygen is represented by the chemical symbol O.\n"
        "Question: What is the chemical symbol for Oxygen?\n"
        "Answer: O\n\n"
        "Reference: The armistice ended World War I in 1918, years after it began in 1914.\n"
        "Question: In which year did World War I end?\n"
        "Answer: 1918\n\n"
    )
    distractor_prefix = (
        "Read the 3 References and answer the question using ONLY the matching Reference. Reply with ONLY the short answer.\n\n"
        "Reference 1: Helium uses He, while Oxygen is represented by the chemical symbol O.\n"
        "Reference 2: Lyon is a culinary hub in France, while Paris along the Seine is the national capital.\n"
        "Reference 3: The armistice ended World War I in 1918.\n"
        "Question: What is the capital city of France?\n"
        "Answer: Paris\n\n"
    )
    multihop_prefix = (
        "Combine both References to answer the question with ONLY the single short answer.\n\n"
        "Reference 1: Project Oak is led by Dr. Sam Lee.\n"
        "Reference 2: Dr. Sam Lee works in Zurich.\n"
        "Question: In which city does the leader of Project Oak work?\n"
        "Answer: Zurich\n\n"
    )

    # Group fact indices by topic so distractors are genuinely close same-topic cousins!
    by_topic: Dict[str, List[int]] = {}
    for idx, (_, _, _, topic) in enumerate(paired_facts):
        by_topic.setdefault(topic, []).append(idx)

    closed_book_facts = []
    open_book_facts = []
    open_book_distractor = []
    for idx, (q, ans, snip, topic) in enumerate(paired_facts):
        closed_book_facts.append(dict(
            prompt=closed_prefix + f"Question: {q}\nAnswer:",
            target=ans,
            question=q,
            topic=topic,
            doc_id=idx,
        ))
        open_book_facts.append(dict(
            prompt=open_prefix + f"Reference: {snip}\nQuestion: {q}\nAnswer:",
            target=ans,
            question=q,
            topic=topic,
        ))
        # Pick 2 deterministic same-topic distractors and rotate gold position across slots 0, 1, 2
        peers = [p for p in by_topic[topic] if p != idx]
        d1 = paired_facts[peers[idx % len(peers)]][2]
        d2 = paired_facts[peers[(idx + 5) % len(peers)]][2]
        slot = idx % 3
        refs = [d1, d2]
        refs.insert(slot, snip)
        open_book_distractor.append(dict(
            prompt=distractor_prefix + f"Reference 1: {refs[0]}\nReference 2: {refs[1]}\nReference 3: {refs[2]}\nQuestion: {q}\nAnswer:",
            target=ans,
            question=q,
            gold_slot=slot,
            topic=topic,
        ))

    open_book_novel = []
    for idx, (snip, q, ans) in enumerate(novel_raw):
        sub = "scenario" if idx < 48 else ("conflict" if idx < 88 else "registry")
        open_book_novel.append(dict(
            prompt=open_prefix + f"Reference: {snip}\nQuestion: {q}\nAnswer:",
            target=ans,
            question=q,
            sub=sub,
        ))

    multi_hop_open_book = []
    for ch in chains:
        multi_hop_open_book.append(dict(
            prompt=multihop_prefix + f"Reference 1: {ch['doc_a']}\nReference 2: {ch['doc_b']}\nQuestion: {ch['question']}\nAnswer:",
            target=ch["answer"],
            question=ch["question"],
            project=ch["project"],
            bridge=ch["bridge"],
            doc_a=ch["doc_a"],
            doc_b=ch["doc_b"],
        ))

    # Build 1,024-document local search corpus (160 fact + 128 novel + 128 multi-hop + 608 plausible distractors!)
    corpus_docs: List[str] = []
    for _, _, snip, _ in paired_facts:
        corpus_docs.append(snip)                        # IDs 0..159 (exact 160 fact docs)
    for snip, _, _ in novel_raw:
        corpus_docs.append(snip)                        # IDs 160..287 (128 novel docs)
    hop_doc_offset = len(corpus_docs)
    for ch in chains:
        corpus_docs.append(ch["doc_a"])
        corpus_docs.append(ch["doc_b"])                 # IDs 288..415 (128 multi-hop docs)

    # 608 rich deterministic topic-matched distractor paragraphs (reaches 1,024 docs total!)
    d_cities = ["Almaty", "Tbilisi", "Baku", "Yerevan", "Skopje", "Tirana", "Sarajevo", "Chisinau",
                "Minsk", "Astana", "Bishkek", "Dushanbe", "Tashkent", "Ashgabat", "Ulaanbaatar", "Thimphu",
                "Vientiane", "Phnom Penh", "Hanoi", "Manila", "Jakarta", "Kuala Lumpur", "Colombo", "Dhaka",
                "Kathmandu", "Muscat", "Doha", "Manama", "Amman", "Beirut", "Tunis", "Algiers"]
    d_regions = ["Central Asia", "the Caucasus", "the Balkans", "Eastern Europe", "Southeast Asia",
                 "South Asia", "the Arabian Peninsula", "North Africa"]
    d_elems = ["Scandium", "Vanadium", "Chromium", "Manganese", "Cobalt", "Gallium", "Germanium", "Selenium",
               "Rubidium", "Strontium", "Yttrium", "Niobium", "Molybdenum", "Ruthenium", "Rhodium", "Cadmium",
               "Indium", "Tellurium", "Cesium", "Lanthanum", "Cerium", "Hafnium", "Tantalum", "Rhenium",
               "Osmium", "Iridium", "Thallium", "Bismuth", "Thorium", "Beryllium", "Lithium", "Silicon"]
    d_syms = ["Sc", "V", "Cr", "Mn", "Co", "Ga", "Ge", "Se", "Rb", "Sr", "Y", "Nb", "Mo", "Ru", "Rh", "Cd",
              "In", "Te", "Cs", "La", "Ce", "Hf", "Ta", "Re", "Os", "Ir", "Tl", "Bi", "Th", "Be", "Li", "Si"]
    for i in range(608):
        m = i % 4
        if m == 0:
            c = d_cities[i % len(d_cities)]
            r = d_regions[(i // 4) % len(d_regions)]
            corpus_docs.append(
                f"Archive note {i}: {c} is a regional administrative and transit center in {r} "
                f"known for historic trade routes, universities, and municipal museums founded in {1820 + (i % 160)}."
            )
        elif m == 1:
            el = d_elems[i % len(d_elems)]
            sy = d_syms[i % len(d_syms)]
            corpus_docs.append(
                f"Material handbook {i}: {el} (symbol {sy}) is used in specialized alloys, optical coatings, "
                f"and laboratory catalysts with melting point {600 + (i * 19) % 2400} Kelvin."
            )
        elif m == 2:
            corpus_docs.append(
                f"Systems manual {i}: Daemon service worker-{i} listens on internal socket {10000 + i} "
                f"and rotates compressed audit logs every {4 + (i % 20)} hours under Linux systemd."
            )
        else:
            corpus_docs.append(
                f"Field chronicle {i}: Expedition Team {100 + i} surveyed highland ridges in {1900 + (i % 120)} "
                f"and cataloged {15 + (i % 90)} alpine botanical specimens along glacial valleys."
            )
    assert len(corpus_docs) == 1024, f"Expected 1024 docs, got {len(corpus_docs)}"

    return dict(
        suites=dict(
            closed_book_facts=closed_book_facts,
            open_book_facts=open_book_facts,
            open_book_distractor=open_book_distractor,
            open_book_novel=open_book_novel,
            multi_hop_open_book=multi_hop_open_book,
            pure_reasoning=pure_reasoning,
        ),
        scratchpad_math=scratchpad_math,
        corpus_docs=corpus_docs,
        hop_doc_offset=hop_doc_offset,
        chains=chains,
    )


# =============================================================================
# 2. 1,024-Document Local BM25 + Character-Trigram Search Engine
# =============================================================================
_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "in", "on", "of", "to", "for", "and", "or",
    "what", "which", "who", "when", "where", "how", "did", "do", "does", "with", "from", "by",
    "into", "that", "this", "it", "its", "as", "at", "be", "city", "year", "used", "makes",
    "called", "known", "name", "number", "operate", "assigned", "director", "coordinator",
}


def _tokenize_search(text: str) -> List[str]:
    toks = re.findall(r"[a-z0-9\-]+", text.lower())
    return [t for t in toks if len(t) > 1 and t not in _STOPWORDS]


class LocalHybridSearchIndex:
    """Fast deterministic BM25 index over 1,024 documents returning Top-K passages (ZERO oracle labels)."""

    def __init__(self, docs: List[str]):
        self.docs = list(docs)
        self.doc_toks = [_tokenize_search(d) for d in self.docs]
        self.doc_tf = [Counter(ts) for ts in self.doc_toks]
        self.doc_len = [max(1, len(ts)) for ts in self.doc_toks]
        self.avgdl = float(np.mean(self.doc_len))
        df = Counter()
        for tf in self.doc_tf:
            for w in tf:
                df[w] += 1
        N = len(self.docs)
        self.idf = {w: math.log(1.0 + (N - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        # Inverted index for fast top-k lookup across 1,024 docs
        self.inv: Dict[str, List[Tuple[int, int]]] = {}
        for i, tf in enumerate(self.doc_tf):
            for w, c in tf.items():
                self.inv.setdefault(w, []).append((i, c))

    def search_topk(self, query: str, k: int = 3) -> List[Tuple[int, str, float]]:
        qtoks = _tokenize_search(query)
        k1, b = 1.5, 0.75
        scores: Dict[int, float] = {}
        for w in qtoks:
            postings = self.inv.get(w)
            if not postings:
                continue
            idf = self.idf[w]
            for i, f in postings:
                dl = self.doc_len[i]
                scores[i] = scores.get(i, 0.0) + idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / self.avgdl))
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        out = [(i, self.docs[i], s) for i, s in ranked]
        if len(out) < k:
            used = {i for i, _, _ in out}
            for i in range(len(self.docs)):
                if i not in used:
                    out.append((i, self.docs[i], 0.0))
                    used.add(i)
                    if len(out) >= k:
                        break
        return out


# =============================================================================
# 3. Lossless Byte-Level Subword Fallback Remapper (0 <UNK> Down to V=4,096!)
# =============================================================================
def _gpt2_bytes_to_unicode() -> Dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(2 ** 8):
        if b not in bs:
            bs.append(b)
            cs.append(2 ** 8 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


class SubwordFallbackVocab:
    """Losslessly restricts ANY byte-level BPE tokenizer to a compact kept vocabulary `V_keep`.

    Guarantees:
      - Every single-byte token (`0..255`) is always included -> ZERO `<UNK>` tokens on ANY UTF-8 string!
      - Encodes any string into compact IDs `0 .. len(kept_orig_ids)-1` using longest-match over kept
        byte-level tokens (strictly deterministic, exact UTF-8 byte round-trip!).
      - When `kept_orig_ids` is the full vocabulary (`None`), acts as exact zero-overhead passthrough!
    """

    def __init__(self, tok, kept_orig_ids: Optional[List[int]] = None):
        self.tok = tok
        self.is_full = (kept_orig_ids is None)
        self.pad_orig_id = int(tok.eos_token_id if tok.eos_token_id is not None else 0)

        if self.is_full:
            self.kept_orig_ids = None
            self.orig_to_compact = None
            self.vocab_size = int(getattr(tok, "vocab_size", len(tok)))
            self.pad_id = self.pad_orig_id
            self._byte_trie = None
            return

        # Deduplicate while preserving exact deterministic order
        seen = set()
        ordered: List[int] = []
        for tid in kept_orig_ids:
            it = int(tid)
            if it not in seen:
                seen.add(it)
                ordered.append(it)
        if self.pad_orig_id not in seen:
            seen.add(self.pad_orig_id)
            ordered.append(self.pad_orig_id)

        # Build exact token -> raw bytes map via GPT-2 byte-level unicode inverse!
        b2u = _gpt2_bytes_to_unicode()
        u2b = {v: k for k, v in b2u.items()}
        vocab = tok.get_vocab()
        id_to_piece = {int(v): k for k, v in vocab.items()}

        # Ensure ALL 256 single-byte tokens exist in `ordered` so round-trip is 100% lossless!
        byte_to_orig: Dict[int, int] = {}
        for tid, piece in id_to_piece.items():
            if len(piece) == 1 and piece in u2b:
                byte_to_orig[u2b[piece]] = tid
        for bval in range(256):
            tid = byte_to_orig.get(bval)
            if tid is not None and tid not in seen:
                seen.add(tid)
                ordered.append(tid)

        self.kept_orig_ids = ordered
        self.orig_to_compact = {orig: i for i, orig in enumerate(ordered)}
        self.vocab_size = len(ordered)
        self.pad_id = self.orig_to_compact[self.pad_orig_id]

        # Build fast byte trie for deterministic greedy longest-match encoding
        trie: Dict = {}
        self.compact_to_bytes: Dict[int, bytes] = {}
        for cid, orig_id in enumerate(ordered):
            piece = id_to_piece.get(orig_id)
            if piece is None:
                continue
            try:
                raw = bytes(u2b[ch] for ch in piece)
            except KeyError:
                # Special token — skip adding to byte trie (never matches plain UTF-8 bytes)
                continue
            if not raw:
                continue
            self.compact_to_bytes[cid] = raw
            node = trie
            for bv in raw:
                nxt = node.get(bv)
                if nxt is None:
                    nxt = {}
                    node[bv] = nxt
                node = nxt
            # Prefer lower orig_id on exact byte collision
            if -1 not in node:
                node[-1] = cid
        self._byte_trie = trie

    def encode(self, text: str) -> List[int]:
        if self.is_full:
            return self.tok.encode(text, add_special_tokens=False)
        raw = text.encode("utf-8")
        n = len(raw)
        out: List[int] = []
        trie = self._byte_trie
        i = 0
        while i < n:
            node = trie
            best_cid = None
            best_end = i
            j = i
            while j < n:
                nxt = node.get(raw[j])
                if nxt is None:
                    break
                node = nxt
                j += 1
                cid = node.get(-1)
                if cid is not None:
                    best_cid = cid
                    best_end = j
            if best_cid is None:
                raise RuntimeError(f"Missing single-byte fallback for byte {raw[i]} in text {text!r}")
            out.append(best_cid)
            i = best_end
        return out

    def decode(self, compact_ids: Sequence[int]) -> str:
        if self.is_full:
            return self.tok.decode(list(compact_ids))
        chunks = [self.compact_to_bytes.get(int(c), b"") for c in compact_ids]
        return b"".join(chunks).decode("utf-8", errors="replace")


def select_core_vocab_ids_pure_weight(
    tok,
    E_orig_cpu: torch.Tensor,     # (V, d) float32/bf16 embed_tokens.weight
    U_spine_cpu: torch.Tensor,    # (d, r) orthonormal Mesh Spine basis
    v_keep: int,
) -> List[int]:
    """Select `v_keep` core vocabulary IDs PURELY from frozen weights + static tokenizer table.

    Always retains:
      1. All 256 single-byte tokens + special tokens (100% lossless zero-<UNK> guarantee).
      2. First `v_keep // 2` fundamental BPE root merges (core structural English/code/digit subwords).
      3. Remaining `v_keep - n_base` tokens ranked by pure-weight Mesh Spine alignment
         (`|| U_spine^T e_v ||_2 / || e_v ||_2`, 100% scale-invariant — drops off-spine encyclopedia nouns!).
    """
    V = E_orig_cpu.shape[0]
    if v_keep >= V:
        return list(range(V))

    b2u = _gpt2_bytes_to_unicode()
    u2b = {v: k for k, v in b2u.items()}
    vocab = tok.get_vocab()
    id_to_piece = {int(v): k for k, v in vocab.items()}

    must_keep = set()
    # 1) All 256 single-byte tokens + EOS/BOS/PAD
    for tid, piece in id_to_piece.items():
        if tid < V and len(piece) == 1 and piece in u2b:
            must_keep.add(tid)
    for sp in (tok.eos_token_id, tok.bos_token_id, tok.pad_token_id):
        if sp is not None and 0 <= int(sp) < V:
            must_keep.add(int(sp))

    # 2) Structural BPE root prefix (first half of budget, guarantees core ASCII/digits/code/grammar subwords)
    n_prefix = min(V, max(1024, v_keep // 2))
    for tid in range(n_prefix):
        must_keep.add(tid)

    kept = sorted(must_keep)
    rem = v_keep - len(kept)
    if rem <= 0:
        return kept[:v_keep]

    # 3) Rank remaining candidate rows by exact Mesh Spine cosine alignment (pure frozen weights!)
    cand_mask = torch.ones(V, dtype=torch.bool)
    cand_mask[kept] = False
    cand_ids = torch.nonzero(cand_mask, as_tuple=False).squeeze(1)

    U = U_spine_cpu.float()
    scores = torch.empty(cand_ids.numel(), dtype=torch.float32)
    bs = 16384
    for st in range(0, cand_ids.numel(), bs):
        ed = min(cand_ids.numel(), st + bs)
        idx = cand_ids[st:ed]
        eb = E_orig_cpu.index_select(0, idx).float()
        en = eb.norm(dim=-1).clamp_min(1e-12)
        proj_n = (eb @ U).norm(dim=-1)
        scores[st:ed] = proj_n / en

    order = torch.argsort(scores.double(), descending=True, stable=True)[:rem]
    extra = cand_ids[order].tolist()
    kept_all = sorted(kept + extra)
    return kept_all


# =============================================================================
# 4. Exact Multi-Token Evaluation, 95% Bootstrap CIs, Auto-Search & BPB Grading
# =============================================================================
def bootstrap_ci95(values: Sequence[float], n_boot: int = 2000) -> Tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n <= 1:
        m = float(arr[0]) if n == 1 else 0.0
        return round(m, 4), round(m, 4)
    rng = np.random.default_rng(12345)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    return round(float(np.quantile(means, 0.025)), 4), round(float(np.quantile(means, 0.975)), 4)


@torch.no_grad()
def evaluate_model_on_suites(
    forward_logits_fn,              # callable(input_ids: LongTensor[B, T]) -> FloatTensor[B, T, V]
    vocab_wrapper: SubwordFallbackVocab,
    suites: Dict[str, List[Dict]],
    dev: torch.device,
    teacher_known_mask: Optional[List[bool]] = None,
    bs: int = 16,
) -> Tuple[Dict[str, Dict], Dict[str, Dict]]:
    """Exact multi-token greedy match, NLL, first-content-token entropy, and 95% bootstrap CIs."""
    summary = {}
    per_item = {}
    pad_id = vocab_wrapper.pad_id

    for sname, items in suites.items():
        n = len(items)
        acc_list: List[float] = []
        nll_list: List[float] = []
        ent_list: List[float] = []
        sub_acc: Dict[str, List[float]] = {}

        encoded = []
        for it in items:
            p_ids = vocab_wrapper.encode(it["prompt"])
            full_ids = vocab_wrapper.encode(it["prompt"] + " " + it["target"])
            p_len = len(p_ids)
            while p_len > 0 and full_ids[:p_len] != p_ids[:p_len]:
                p_len -= 1
            tgt_ids = full_ids[p_len:]
            if not tgt_ids:
                tgt_ids = vocab_wrapper.encode(" " + it["target"])
                full_ids = p_ids + tgt_ids
                p_len = len(p_ids)
            c_off = 0
            for k, tid in enumerate(tgt_ids):
                if vocab_wrapper.decode([tid]).strip() != "":
                    c_off = k
                    break
            encoded.append((full_ids, p_len, tgt_ids, c_off, it))

        for st in range(0, n, bs):
            chunk = encoded[st:st + bs]
            max_len = max(len(x[0]) for x in chunk)
            inp = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=dev)
            for bi, (fids, _, _, _, _) in enumerate(chunk):
                inp[bi, :len(fids)] = torch.tensor(fids, dtype=torch.long, device=dev)

            logits_all = forward_logits_fn(inp)  # (B, max_len, V) float32 on dev

            for bi, (fids, p_len, tgt_ids, c_off, it) in enumerate(chunk):
                n_t = len(tgt_ids)
                pos_start = p_len - 1
                lspan = logits_all[bi, pos_start:pos_start + n_t, :].float()  # (n_t, V)
                logp = F.log_softmax(lspan, dim=-1)

                logp_c = logp[c_off]
                probs_c = logp_c.exp()
                ent = float((-(probs_c * logp_c).sum() / math.log(2.0)).item())

                preds = lspan.argmax(dim=-1).tolist()
                hit = 1.0 if all(int(preds[k]) == int(tgt_ids[k]) for k in range(n_t)) else 0.0
                seq_nll = float(sum(-logp[k, int(tgt_ids[k])].item() for k in range(n_t)))

                acc_list.append(hit)
                nll_list.append(seq_nll)
                ent_list.append(ent)
                if "sub" in it:
                    sub_acc.setdefault(it["sub"], []).append(hit)

        ci_lo, ci_hi = bootstrap_ci95(acc_list)
        res = dict(
            n=n,
            acc=round(float(np.mean(acc_list)), 4),
            ci95=[ci_lo, ci_hi],
            mean_nll=round(float(np.mean(nll_list)), 4),
            mean_entropy_bits=round(float(np.mean(ent_list)), 4),
        )
        if sub_acc:
            res["by_sub"] = {k: round(float(np.mean(v)), 4) for k, v in sub_acc.items()}
        if teacher_known_mask is not None and sname in ("closed_book_facts", "open_book_facts", "open_book_distractor"):
            km = [i for i, ok in enumerate(teacher_known_mask) if ok]
            if km:
                k_acc = [acc_list[i] for i in km]
                k_lo, k_hi = bootstrap_ci95(k_acc)
                res["teacher_known_n"] = len(km)
                res["teacher_known_acc"] = round(float(np.mean(k_acc)), 4)
                res["teacher_known_ci95"] = [k_lo, k_hi]
                if sname == "closed_book_facts":
                    ent_wrong = [ent_list[i] for i in km if acc_list[i] < 0.5]
                    ent_right = [ent_list[i] for i in km if acc_list[i] >= 0.5]
                    if ent_wrong and ent_right:
                        wins = sum(
                            1.0 if ew > er else (0.5 if ew == er else 0.0)
                            for ew in ent_wrong for er in ent_right
                        )
                        res["entropy_auroc_forgotten"] = round(wins / float(len(ent_wrong) * len(ent_right)), 4)

        summary[sname] = res
        per_item[sname] = dict(acc=acc_list, nll=nll_list, ent=ent_list)

    return summary, per_item


@torch.no_grad()
def greedy_generate_short(
    forward_logits_fn,
    vocab_wrapper: SubwordFallbackVocab,
    prompts: List[str],
    dev: torch.device,
    max_new_tokens: int = 18,
    stop_str: str = "\n",
    bs: int = 16,
) -> List[str]:
    """Deterministic greedy short generation (`0.0` randomness) for scratchpad expressions & multi-hop bridges."""
    pad_id = vocab_wrapper.pad_id
    outputs: List[str] = []
    for st in range(0, len(prompts), bs):
        chunk_p = prompts[st:st + bs]
        enc = [vocab_wrapper.encode(p) for p in chunk_p]
        B = len(enc)
        # Left-pad cleanly? No — use right-pad + track per-row active length so causal position IDs stay exact!
        cur = [list(e) for e in enc]
        done = [False] * B
        gen_toks: List[List[int]] = [[] for _ in range(B)]

        for _ in range(max_new_tokens):
            if all(done):
                break
            max_l = max(len(c) for c in cur)
            inp = torch.full((B, max_l), pad_id, dtype=torch.long, device=dev)
            for bi, c in enumerate(cur):
                inp[bi, :len(c)] = torch.tensor(c, dtype=torch.long, device=dev)
            logits = forward_logits_fn(inp)
            for bi in range(B):
                if done[bi]:
                    continue
                pos = len(cur[bi]) - 1
                nxt = int(logits[bi, pos, :].argmax(dim=-1).item())
                cur[bi].append(nxt)
                gen_toks[bi].append(nxt)
                txt = vocab_wrapper.decode(gen_toks[bi])
                if stop_str in txt:
                    done[bi] = True

        for bi in range(B):
            txt = vocab_wrapper.decode(gen_toks[bi])
            if stop_str in txt:
                txt = txt.split(stop_str, 1)[0]
            outputs.append(txt.strip())
    return outputs


@torch.no_grad()
def evaluate_auto_lookup_and_multihop(
    forward_logits_fn,
    vocab_wrapper: SubwordFallbackVocab,
    bench: Dict,
    search_index: LocalHybridSearchIndex,
    closed_per_item: Dict[str, List[float]],
    teacher_known_mask: List[bool],
    ent_thresholds: Sequence[float],
    dev: torch.device,
) -> Dict:
    """Real End-to-End Automatic Top-3 Search Loop + Real 2-Hop Iterative Search + Scratchpad Math!"""
    distractor_prefix = (
        "Read the 3 References and answer the question using ONLY the matching Reference. Reply with ONLY the short answer.\n\n"
        "Reference 1: Helium uses He, while Oxygen is represented by the chemical symbol O.\n"
        "Reference 2: Lyon is a culinary hub in France, while Paris along the Seine is the national capital.\n"
        "Reference 3: The armistice ended World War I in 1918.\n"
        "Question: What is the capital city of France?\n"
        "Answer: Paris\n\n"
    )
    closed_items = bench["suites"]["closed_book_facts"]
    retrieved_items = []
    ret_top1_hits = 0
    ret_top3_hits = 0
    for i, it in enumerate(closed_items):
        hits = search_index.search_topk(it["question"], k=3)
        hit_ids = [h[0] for h in hits]
        if hit_ids[0] == i:
            ret_top1_hits += 1
        if i in hit_ids:
            ret_top3_hits += 1
        retrieved_items.append(dict(
            prompt=(
                distractor_prefix
                + f"Reference 1: {hits[0][1]}\nReference 2: {hits[1][1]}\nReference 3: {hits[2][1]}\n"
                + f"Question: {it['question']}\nAnswer:"
            ),
            target=it["target"],
            question=it["question"],
        ))

    ret_sum, ret_per = evaluate_model_on_suites(
        forward_logits_fn, vocab_wrapper, dict(ret_top3=retrieved_items), dev=dev, bs=16
    )
    cb_acc = closed_per_item["acc"]
    cb_ent = closed_per_item["ent"]
    rt_acc = ret_per["ret_top3"]["acc"]
    km = [i for i, ok in enumerate(teacher_known_mask) if ok]

    ops = {}
    for th in ent_thresholds:
        trig = [1.0 if cb_ent[i] > th else 0.0 for i in range(len(cb_acc))]
        comb = [rt_acc[i] if trig[i] > 0.5 else cb_acc[i] for i in range(len(cb_acc))]
        ops[f"H_gt_{th:.2f}b"] = dict(
            threshold_bits=round(float(th), 3),
            search_trigger_rate=round(float(np.mean(trig)), 4),
            all_acc=round(float(np.mean(comb)), 4),
            teacher_known_acc=round(float(np.mean([comb[i] for i in km])), 4) if km else 0.0,
        )

    # --- Real 2-Hop Iterative Search Loop (ZERO oracle Doc B! Model extracts bridge entity from Hop 1!) ---
    hop1_prefix = (
        "Extract ONLY the person's full name (and ID if shown) mentioned in the Reference.\n\n"
        "Reference: Project Oak is led by Dr. Sam Lee.\n"
        "Person: Sam Lee\n\n"
    )
    multihop_prefix = (
        "Combine both References to answer the question with ONLY the single short answer.\n\n"
        "Reference 1: Project Oak is led by Dr. Sam Lee.\n"
        "Reference 2: Dr. Sam Lee works in Zurich.\n"
        "Question: In which city does the leader of Project Oak work?\n"
        "Answer: Zurich\n\n"
    )
    chains = bench["chains"]
    hop1_docs = []
    hop1_prompts = []
    hop1_ret_hits = 0
    for i, ch in enumerate(chains):
        h1 = search_index.search_topk(ch["question"], k=1)[0]
        if h1[1] == ch["doc_a"]:
            hop1_ret_hits += 1
        hop1_docs.append(h1[1])
        hop1_prompts.append(hop1_prefix + f"Reference: {h1[1]}\nPerson:")

    extracted_bridges = greedy_generate_short(forward_logits_fn, vocab_wrapper, hop1_prompts, dev=dev, max_new_tokens=12, bs=16)

    hop2_items = []
    hop2_ret_hits = 0
    for i, ch in enumerate(chains):
        bridge_q = extracted_bridges[i] if extracted_bridges[i] else ch["question"]
        # Retrieve Hop-2 doc using ONLY the model's extracted bridge entity + question keywords!
        h2_cands = search_index.search_topk(bridge_q + " " + ch["question"], k=3)
        # Pick top retrieved doc that isn't identical to Hop-1 doc
        doc2 = h2_cands[0][1]
        for _, dtxt, _ in h2_cands:
            if dtxt != hop1_docs[i]:
                doc2 = dtxt
                break
        if doc2 == ch["doc_b"]:
            hop2_ret_hits += 1
        hop2_items.append(dict(
            prompt=multihop_prefix + f"Reference 1: {hop1_docs[i]}\nReference 2: {doc2}\nQuestion: {ch['question']}\nAnswer:",
            target=ch["answer"],
            question=ch["question"],
        ))
    mh_sum, _ = evaluate_model_on_suites(forward_logits_fn, vocab_wrapper, dict(mh_auto=hop2_items), dev=dev, bs=16)

    # --- Optional 0-Byte Arithmetic Scratchpad Check (Reported Separately!) ---
    sp_items = bench["scratchpad_math"]
    sp_preds = greedy_generate_short(
        forward_logits_fn, vocab_wrapper, [x["prompt"] for x in sp_items], dev=dev, max_new_tokens=18, bs=16
    )
    sp_hits = []
    sp_valid_syntax = 0
    for pred_expr, it in zip(sp_preds, sp_items):
        # Strictly safe arithmetic-only sandbox (`0-9 + - * / ( )` only!)
        clean = pred_expr.strip().rstrip(".")
        ok = 0.0
        if clean and re.fullmatch(r"[0-9\s\+\-\*\/\(\)\.]+", clean):
            try:
                val = eval(clean, {"__builtins__": {}}, {})
                sp_valid_syntax += 1
                if abs(float(val) - float(it["target_val"])) < 1e-6:
                    ok = 1.0
            except Exception:
                pass
        sp_hits.append(ok)

    return dict(
        corpus_docs=len(search_index.docs),
        single_hop_bm25_top1_acc=round(ret_top1_hits / float(len(closed_items)), 4),
        single_hop_bm25_top3_acc=round(ret_top3_hits / float(len(closed_items)), 4),
        always_search_top3_all_acc=ret_sum["ret_top3"]["acc"],
        always_search_top3_known_acc=round(float(np.mean([rt_acc[i] for i in km])), 4) if km else 0.0,
        operating_points=ops,
        multihop_auto=dict(
            n=len(chains),
            hop1_ret_acc=round(hop1_ret_hits / float(len(chains)), 4),
            hop2_ret_acc=round(hop2_ret_hits / float(len(chains)), 4),
            end_to_end_acc=mh_sum["mh_auto"]["acc"],
            ci95=mh_sum["mh_auto"]["ci95"],
            sample_bridges=extracted_bridges[:4],
        ),
        scratchpad_math=dict(
            n=len(sp_items),
            valid_expr_rate=round(sp_valid_syntax / float(len(sp_items)), 4),
            acc=round(float(np.mean(sp_hits)), 4),
            ci95=list(bootstrap_ci95(sp_hits)),
            sample_exprs=sp_preds[:4],
        ),
    )


@torch.no_grad()
def evaluate_five_suite_bpb(
    forward_logits_fn,
    vocab_wrapper: SubwordFallbackVocab,
    orig_tok,
    eval_bundle_path: str,
    dev: torch.device,
    n_seq_per_suite: int = 8,
) -> Dict[str, float]:
    """Apples-to-apples Bits-Per-Byte (BPB) across all 5 Milestone-1 suites (`eval_bundle.pt`).

    Fixes Stage 2's silent `{}` key bug by reading `eb["test_suites"]` (`prose / code / math /
    foreign_struct / weird_stress`) and converting NLL into exact UTF-8 Bits-Per-Byte so different
    vocabulary sizes (`248,320 -> 4,096`) are 100% comparable!
    """
    if not os.path.exists(eval_bundle_path):
        raise FileNotFoundError(f"eval_bundle.pt not found at {eval_bundle_path}")
    eb = torch.load(eval_bundle_path, map_location="cpu", weights_only=False)
    suites_dict = eb["test_suites"]
    suite_keys = ("prose", "code", "math", "foreign_struct", "weird_stress")

    bpb_out: Dict[str, float] = {}
    for sk in suite_keys:
        if sk not in suites_dict:
            raise KeyError(f"Expected suite {sk!r} in eval_bundle['test_suites'], found {list(suites_dict.keys())}")
        raw_ids = suites_dict[sk][:n_seq_per_suite]  # (B, T)
        total_nats = 0.0
        total_bytes = 0

        for bi in range(raw_ids.shape[0]):
            orig_seq = raw_ids[bi].tolist()
            if vocab_wrapper.is_full:
                seq_ids = orig_seq
                n_bytes = max(1, len(orig_tok.decode(orig_seq[1:]).encode("utf-8")))
            else:
                text = orig_tok.decode(orig_seq)
                seq_ids = vocab_wrapper.encode(text)
                if len(seq_ids) < 2:
                    continue
                n_bytes = max(1, len(vocab_wrapper.decode(seq_ids[1:]).encode("utf-8")))
            # Cap extreme byte-fallback sequence length cleanly for fast exact scoring
            if len(seq_ids) > 384:
                seq_ids = seq_ids[:384]
                n_bytes = max(1, len(vocab_wrapper.decode(seq_ids[1:]).encode("utf-8")))

            inp = torch.tensor([seq_ids], dtype=torch.long, device=dev)
            logits = forward_logits_fn(inp)[0, :-1, :].float()  # (T-1, V)
            tgt = inp[0, 1:]
            nats = float(F.cross_entropy(logits, tgt, reduction="sum").item())
            total_nats += nats
            total_bytes += n_bytes

        bpb_out[sk] = round((total_nats / math.log(2.0)) / float(max(1, total_bytes)), 4)

    bpb_out["all4_mean_bpb"] = round(float(np.mean([bpb_out[k] for k in ("prose", "code", "math", "foreign_struct")])), 4)
    bpb_out["all5_mean_bpb"] = round(float(np.mean([bpb_out[k] for k in suite_keys])), 4)
    return bpb_out


# =============================================================================
# 5. Local Self-Test (< 3s on CPU)
# =============================================================================
def run_local_self_test():
    t0 = time.perf_counter()
    bench = build_oblivion_benchmark_suites()
    s = bench["suites"]
    idx = LocalHybridSearchIndex(bench["corpus_docs"])

    # 1) Verify 1,024-doc BM25 top-1 & top-3 retrieval on all 160 closed-book questions
    top1 = sum(1 for i, it in enumerate(s["closed_book_facts"]) if idx.search_topk(it["question"], k=3)[0][0] == i)
    top3 = sum(1 for i, it in enumerate(s["closed_book_facts"]) if i in [h[0] for h in idx.search_topk(it["question"], k=3)])

    # 2) Verify 2-hop retrieval recall (Hop 1 via question, Hop 2 via bridge entity)
    mh_h1 = sum(1 for ch in bench["chains"] if idx.search_topk(ch["question"], k=1)[0][1] == ch["doc_a"])
    mh_h2 = sum(
        1 for ch in bench["chains"]
        if any(d == ch["doc_b"] for _, d, _ in idx.search_topk(ch["bridge"] + " " + ch["question"], k=3))
    )

    # 3) Verify SubwordFallbackVocab 100% lossless round-trip with a synthetic byte-level BPE mock
    b2u = _gpt2_bytes_to_unicode()
    mock_vocab = {b2u[b]: b for b in range(256)}
    # Add a few multi-byte tokens and EOS
    extras = ["the", " of", " is", " Vespera", " Kilimanjaro", " --turbo", " Python", "<|endoftext|>"]
    for j, ex in enumerate(extras):
        if ex == "<|endoftext|>":
            mock_vocab[ex] = 256 + j
        else:
            piece = "".join(b2u[bv] for bv in ex.encode("utf-8"))
            mock_vocab[piece] = 256 + j

    class _MockTok:
        eos_token_id = 256 + len(extras) - 1
        bos_token_id = None
        pad_token_id = None
        vocab_size = len(mock_vocab)
        def get_vocab(self):
            return mock_vocab

    # Keep ONLY 256 byte tokens + 2 common tokens (drop Vespera, Kilimanjaro, --turbo!)
    vw = SubwordFallbackVocab(_MockTok(), kept_orig_ids=list(range(258)))
    all_texts = (
        [it["prompt"] + " " + it["target"] for sn in s for it in s[sn]]
        + bench["corpus_docs"][:200]
        + ["Dr. Maren Solis --turbo 磁场 Vespera Kilimanjaro 412!"]
    )
    mismatches = 0
    for txt in all_texts:
        ids = vw.encode(txt)
        dec = vw.decode(ids)
        if dec != txt:
            mismatches += 1

    res = dict(
        mode="benchmark_and_search_self_test",
        pass_all=(mismatches == 0 and top3 / 160.0 > 0.85 and mh_h1 / 64.0 > 0.90 and mh_h2 / 64.0 > 0.90),
        suite_counts={k: len(v) for k, v in s.items()},
        scratchpad_count=len(bench["scratchpad_math"]),
        total_items=sum(len(v) for v in s.values()) + len(bench["scratchpad_math"]),
        corpus_docs=len(bench["corpus_docs"]),
        bm25_1024_top1=round(top1 / 160.0, 4),
        bm25_1024_top3=round(top3 / 160.0, 4),
        multihop_hop1_recall=round(mh_h1 / 64.0, 4),
        multihop_hop2_recall=round(mh_h2 / 64.0, 4),
        subword_roundtrip_mismatches=mismatches,
        elapsed_sec=round(time.perf_counter() - t0, 2),
    )
    print(json.dumps(res, indent=2), flush=True)
    assert res["pass_all"], f"Benchmark self-test failed: {res}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["self_test"], default="self_test")
    args = ap.parse_args()
    run_local_self_test()


if __name__ == "__main__":
    main()
