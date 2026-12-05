#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
#  Copyright 2025 Carlos Eduardo Sequeiros Borja <carseq@amu.edu.pl>
#  

import gc
import os
import json
import warnings
import numpy as np
import MDAnalysis as mda
import multiprocessing as mp
from MDAnalysis.analysis.align import rotation_matrix as mdarot


def get_valid_invalid_codes(database):
    valid, invalid = [], []
    for code in database.keys():
        if database[code] is None:
            invalid.append(code)
        else:
            valid.append(code)
    return valid, invalid

def _export_triads(codes, database):
    DB_PATH = "/media/casebor/e5a88398-bb94-4e21-9e17-a96197885a3c/PDB_database/mmCIF"
    for code in codes:
        filepath = "{}/{}/{}.cif.gz".format(DB_PATH, code[1:3], code)
        for i,dist in enumerate(database[code]):
            # print(code, i)
            if os.path.isfile("triads/{}_dist_{:0>2}.pdb".format(code, i+1)):
                continue
            prot = mda.Universe(filepath)
            at_ids = np.array([], dtype=int)
            output = mda.AtomGroup([],prot)
            for res in dist:
                _at_ids = prot.select_atoms("chainID {} and resid {}".format(res["chain"], res["resid"])).ids
                at_ids = np.hstack((at_ids, _at_ids))
            at_ids = np.unique(at_ids).astype(int)
            for ati in at_ids:
                output += prot.select_atoms("id {}".format(ati))
            _com = np.average(output.positions, axis=0)
            output.positions -= _com
            output.write("triads/{}_dist_{:0>2}.pdb".format(code, i+1))
            output.positions += _com
            output.trajectory.close()
            prot.trajectory.close()
            del prot, at_ids, output, _com
    gc.collect()

def split_codes(codelist, nproc):
    fsize = int(np.ceil(len(codelist)/nproc))
    fout = []
    for i in range(nproc):
        fout.append(codelist[i*fsize:(i+1)*fsize])
    return fout

def _get_missing(codes, database):
    if not os.path.isdir("triads"):
        return codes
    new_codes = []
    for code in codes:
        done_pdb = True
        for i,dist in enumerate(database[code]):
            pdbout = "triads/{}_dist_{:0>2}.pdb".format(code, i+1)
            done_pdb &= os.path.isfile(pdbout)
        if not done_pdb:
            new_codes.append(code)
    return new_codes


def build_triads_from_db_parallel(dbpath, nproc=10):
    with open(dbpath, "r") as instream:
        database = json.load(instream)
    valids, invalids = get_valid_invalid_codes(database)
    print("Total entries:", len(valids)+len(invalids))
    print("\tValid entries:", len(valids), "\tInvalid entries:", len(invalids))
    i = 0
    for c in valids:
        i += len(database[c])
    print("Total files at the end:", i)
    os.makedirs("triads", exist_ok=True)
    n_valids = _get_missing(valids, database)
    # print(n_valids)
    batches = split_codes(n_valids, nproc)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        processing = []
        pool = mp.Pool(processes=nproc)
        for b in batches:
            processing.append(pool.apply_async(_export_triads, args=(b,database.copy())))
        for p in processing:
            p.get()
        pool.close()


def filter_atoms(protein):
    ser_keys = ["N","CA","C","O","CB","OG"]
    his_keys = ["N","CA","C","O","CB","CG","ND1","CD2","CE1","NE2"]
    asp_keys = ["N","CA","C","O","CB","CG","OD1","OD2"]
    filtered = mda.AtomGroup([], protein)
    ser_prot = protein.select_atoms("resname SER")
    his_prot = protein.select_atoms("resname HIS")
    asp_prot = protein.select_atoms("resname ASP")
    for at in ser_prot:
        at.chainID = "A"
        at.residue.resid = 1
    for at in his_prot:
        at.chainID = "B"
        at.residue.resid = 5
    for at in asp_prot:
        at.chainID = "C"
        at.residue.resid = 9
    for name in ser_keys:
        filtered += ser_prot.select_atoms("name {}".format(name))[0]
    for name in his_keys:
        filtered += his_prot.select_atoms("name {}".format(name))[0]
    for name in asp_keys:
        filtered += asp_prot.select_atoms("name {}".format(name))[0]
    return filtered

def get_pairfit_atoms(protein):
    atom_pairs = [("SER", "N"), ("SER", "CA"), ("SER", "CB"), ("SER", "C"),
                  ("HIS", "N"), ("HIS", "CA"), ("HIS", "CB"), ("HIS", "C"),
                  ("ASP", "N"), ("ASP", "CA"), ("ASP", "CB"), ("ASP", "C")]
    atoms = mda.AtomGroup([], protein)
    for rn,an in atom_pairs:
        atom = protein.select_atoms("resname {} and name {}".format(rn, an))
        if len(atom) > 1:
            atom = atom[0]
        atoms += atom
    return atoms

def fit_triads(ref_path):
    os.makedirs("aligned", exist_ok=True)
    triad_files = [os.path.join("triads",f) for f in os.listdir("triads")]
    triad_files.sort()
    ref_prot = mda.Universe(ref_path)
    ref_atoms = get_pairfit_atoms(ref_prot)
    ref_com = ref_atoms.positions.mean(axis=0)
    codes = []
    rmsds = []
    # print("Ref:", ref_atoms.positions.shape)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for pf in triad_files:
            _f = os.path.join("aligned", os.path.basename(pf))
            if os.path.isfile(_f):
                continue
            try:
                prot = mda.Universe(pf)
            except IndexError:
                print("IndexError in file {}".format(pf))
                continue
            prot_to_move = get_pairfit_atoms(prot)
            if prot_to_move.positions.shape != (12,3):
                print("Error in file {}".format(pf))
                continue
            # print("Move:", prot_to_move.positions.shape, pf)
            prot_com = prot_to_move.positions.mean(axis=0)
            r, rmsd = mdarot(prot_to_move.positions - prot_com,
                             ref_atoms.positions - ref_com)
            prot.atoms.positions = ((prot.atoms.positions-prot_com) @ r.T + ref_com)
            try:
                _prot = filter_atoms(prot)
            except IndexError:
                print("IndexError in file {}".format(pf))
                continue
            codes.append((os.path.basename(pf)[:-4]))
            rmsds.append((rmsd))
            _prot.atoms.write(_f)
            prot.trajectory.close()
            del prot, prot_to_move, prot_com
    results = np.array([codes,rmsds])
    return results

def make_pymol_groups(data, refpath):
    rmsds = data[1].astype(float)
    mask1 = rmsds < 0.5
    mask2 = np.all([rmsds >= 0.5, rmsds < 1.0], axis=0)
    mask3 = np.all([rmsds >= 1.0, rmsds < 1.5], axis=0)
    mask4 = np.all([rmsds >= 1.5, rmsds < 2.0], axis=0)
    mask5 = np.all([rmsds >= 2.0, rmsds < 2.5], axis=0)
    mask6 = np.all([rmsds >= 2.5, rmsds < 3.0], axis=0)
    mask7 = np.all([rmsds >= 3.0, rmsds < 3.5], axis=0)
    mask8 = np.all([rmsds >= 3.5, rmsds < 4.0], axis=0)
    mask9 = rmsds >= 4.0
    assert np.sum(mask1&mask2&mask3&mask4&mask5&mask6&mask7&mask8&mask9) == 0
    g1 = data[0][mask1]
    g2 = data[0][mask2]
    g3 = data[0][mask3]
    g4 = data[0][mask4]
    g5 = data[0][mask5]
    g6 = data[0][mask6]
    g7 = data[0][mask7]
    g8 = data[0][mask8]
    g9 = data[0][mask9]
    groups = [g1, g2, g3, g4, g5, g6, g7, g8, g9]
    pymscript = "load {}\n".format(refpath)
    for gid, group in enumerate(groups):
        if len(group) == 0:
            continue
        pymscript += "group gp_{:0>2},\n".format(gid+1)
        for elem in group:
            pymscript += "load aligned/{}.pdb\n".format(elem)
            pymscript += "group gp_{:0>2},{}\n".format(gid+1, elem)
    pymscript += "hide everything, all\nshow lines, all\n"
    pymscript += "care_color_HH all\n"
    with open("groups_test.pml", "w") as outstream:
        outstream.write(pymscript)



# build_triads_from_db_parallel("search_5A_singlechain_list.json")
rmsds = fit_triads("ref_test.pdb")
make_pymol_groups(rmsds, "ref_test.pdb")

def function():
    files = [os.path.join("aligned",f) for f in os.listdir("aligned")]
    test = ["trajin {}\n".format(f) for f in files]
    out = "".join(test)
    with open("cluster_test.in", "w") as outstream:
        outstream.write(out)