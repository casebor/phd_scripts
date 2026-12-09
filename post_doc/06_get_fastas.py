#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
#  Copyright 2026 Carlos Eduardo Sequeiros Borja <carseq@amu.edu.pl>
#  


import io
import os
import json
import gzip
import time
import requests
import warnings
from collections import defaultdict
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.PDB.MMCIFParser import MMCIFParser

BASE = "https://rest.uniprot.org"


def get_valid_dists(database):
    valids, distances = [], []
    for code in database.keys():
        if database[code] is None:
            continue
        else:
            valids.append(code)
            distances.append(database[code])
    return valids, distances

def get_valid_uniprots(dbpath):
    with open(dbpath, "r") as instream:
        database = json.load(instream)
    codes, distances = get_valid_dists(database)
    DB_PATH = "/media/casebor/e5a88398-bb94-4e21-9e17-a96197885a3c/PDB_database/mmCIF"
    parser = MMCIFParser()
    uniprots = defaultdict(set)
    for code,chdist in zip(codes, distances):
        filepath = "{}/{}/{}.cif.gz".format(DB_PATH, code[1:3], code)
        with gzip.open(filepath, "rt") as gf:
            _entries = MMCIF2Dict(io.StringIO(gf.read()))
        with gzip.open(filepath, "rt") as gf:
            _temp = parser.get_structure(code, gf)
        _chains = [c.id for c in _temp.get_chains()]
        if len(_entries["_struct_ref_seq.pdbx_db_accession"]) != len(_chains):
            print("*"*40)
            print("Error in: " + filepath)
            print(_entries["_struct_ref_seq.pdbx_db_accession"])
            print(_chains)
            print("*"*40)
        _values = dict(zip(_chains,_entries["_struct_ref_seq.pdbx_db_accession"]))
        for d in chdist:
            for atom in d:
                try:
                    uniprots[code].add(_values[atom["chain"]])
                except KeyError:
                    print(code, atom)
                    print(_entries["_struct_ref_seq.pdbx_db_accession"])
                    print(_chains)
    # uniprots = list(uniprots)
    # uniprots.sort()
    results = {}
    for key,value in uniprots.items():
        results[key] = list(value)
    return results

def function():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        results = get_valid_uniprots("search_5A_singlechain_list.json")
        print(len(results))
        with open("codes_uniprots.json", "w") as outs:
            outs.write(json.dumps(results, indent=2))


def download_uniprots(dbpath):
    with open(dbpath, "r") as instream:
        database = json.load(instream)
    uniprots = []
    for unis in database.values():
        uniprots.extend(unis)
    uniprots.sort()
    url = "https://rest.uniprot.org/uniprotkb/{}.fasta"
    os.makedirs("uniprots", exist_ok=True)
    for code in uniprots:
        outpath = os.path.join("uniprots", code+".fasta")
        if os.path.isfile(outpath):
            continue
        _req = requests.get(url.format(code))
        if _req.status_code != 200:
            print("Code {} not found in UniProt".format(code))
            continue
        if not _req.text.startswith(">"):
            print("Code {} has empty UniProt".format(code))
            continue
        with open(outpath, "w") as out:
            out.write(_req.text)
    print("Sequences saved")


download_uniprots("test_uniprot.json")
