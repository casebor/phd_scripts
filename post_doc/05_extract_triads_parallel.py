#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
#  Copyright 2025 Carlos Eduardo Sequeiros Borja <carseq@amu.edu.pl>
#  

import gc
import os
import json
import time
import warnings
import numpy as np
import MDAnalysis as mda
import multiprocessing as mp
from MDAnalysis.analysis.align import rotation_matrix as mdarot

#-------------------- First block START --------------------#

def get_codes_at_dists(database, dist1, dist2):
    valid = set()
    invalid = []
    for code in database.keys():
        if database[code] is None:
            invalid.append(code)
        else:
            for entry in database[code]:
                if entry[0]["dist"] <= dist1 and entry[3]["dist"] <= dist2:
                    valid.add(code)
    valid = list(valid)
    valid.sort()
    invalid.sort()
    return valid, invalid

def _get_missing_triads(codes, database):
    if not os.path.isdir("triads"):
        return codes
    new_codes = []
    for code in codes:
        done_pdb = True
        for i,dist in enumerate(database[code]):
            pdbout = "triads/{}_{}_{:0>2}.pdb".format(code, dist[0]["chain"], i+1)
            done_pdb &= os.path.isfile(pdbout)
        if not done_pdb:
            new_codes.append(code)
    return new_codes

def split_codes(codelist, nproc):
    fsize = int(np.ceil(len(codelist)/nproc))
    fout = []
    for i in range(nproc):
        fout.append(codelist[i*fsize:(i+1)*fsize])
    return fout

def _process_code_triad(protfile, code, data):
    prot = mda.Universe(protfile)
    for i,dist in enumerate(data):
        outpath = "triads/{}_{}_{:0>2}.pdb".format(code, dist[0]["chain"], i+1)
        if os.path.isfile(outpath):
            continue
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
        output.write(outpath)
        output.positions += _com
        del at_ids, output, _com
    prot.trajectory.close()
    del prot

def _export_triads(codes, database):
    DB_PATH = "/media/casebor/e5a88398-bb94-4e21-9e17-a96197885a3c/PDB_database_03_12_2026/mmCIF"
    for code in codes:
        filepath = "{}/{}/{}.cif.gz".format(DB_PATH, code[1:3], code)
        _process_code_triad(filepath, code, database[code])
        # prot = mda.Universe(filepath)
        # for i,dist in enumerate(database[code]):
        #     outpath = "triads/{}_{}_{:0>2}.pdb".format(code, dist[0]["chain"], i+1)
        #     if os.path.isfile(outpath):
        #         continue
        #     at_ids = np.array([], dtype=int)
        #     output = mda.AtomGroup([],prot)
        #     for res in dist:
        #         _at_ids = prot.select_atoms("chainID {} and resid {}".format(res["chain"], res["resid"])).ids
        #         at_ids = np.hstack((at_ids, _at_ids))
        #     at_ids = np.unique(at_ids).astype(int)
        #     for ati in at_ids:
        #         output += prot.select_atoms("id {}".format(ati))
        #     _com = np.average(output.positions, axis=0)
        #     output.positions -= _com
        #     output.write(outpath)
        #     output.positions += _com
        #     del at_ids, output, _com
        # prot.trajectory.close()
        # del prot
    gc.collect()

def build_triads_from_db_parallel(dbpath, dist1=5.0, dist2=5.0, nproc=10):
    with open(dbpath, "r") as instream:
        database = json.load(instream)
    valids, invalids = get_codes_at_dists(database, dist1, dist2)
    print("Total entries:", len(valids)+len(invalids))
    print("\tValid entries:", len(valids), "\tInvalid entries:", len(invalids))
    i = 0
    for c in valids:
        i += len(database[c])
    print("Total files at the end:", i)
    os.makedirs("triads", exist_ok=True)
    n_valids = _get_missing_triads(valids, database)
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

def build_triads_from_db_serial(dbpath, dist1=5.0, dist2=5.0):
    with open(dbpath, "r") as instream:
        database = json.load(instream)
    valids, invalids = get_codes_at_dists(database, dist1, dist2)
    print("Total entries:", len(valids)+len(invalids))
    print("\tValid entries:", len(valids), "\tInvalid entries:", len(invalids))
    i = 0
    for c in valids:
        i += len(database[c])
    print("Total files at the end:", i)
    os.makedirs("triads", exist_ok=True)
    n_valids = _get_missing_triads(valids, database)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _export_triads(valids, database)

#-------------------- First block END --------------------#

#-------------------- Second block START --------------------#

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

def _align_triads_to(ref_path, triad_files):
    codes = []
    rmsds = []
    ref_prot = mda.Universe(ref_path)
    ref_atoms = get_pairfit_atoms(ref_prot)
    ref_com = ref_atoms.positions.mean(axis=0)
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
    ref_prot.trajectory.close()
    return (codes, rmsds)

def fit_triads_parallel(ref_path, nproc=10):
    os.makedirs("aligned", exist_ok=True)
    triad_files = [os.path.join("triads",f) for f in os.listdir("triads")]
    triad_files.sort()
    batches = split_codes(triad_files, nproc)
    code_rmsds = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        processing = []
        pool = mp.Pool(processes=nproc)
        for b in batches:
            processing.append(pool.apply_async(_align_triads_to, args=(ref_path,b)))
        for p in processing:
            code_rmsds.append(p.get())
        pool.close()
    codes = []
    rmsds = []
    for c,r in code_rmsds:
        codes.extend(c)
        rmsds.extend(r)
    results = np.array([codes,rmsds])
    return results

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

def make_cluster_input():
    files = [os.path.join("aligned",f) for f in os.listdir("aligned")]
    test = ["trajin {}\n".format(f) for f in files]
    out = "parm Tfcut2_ref_prot.pdb\ntrajin Tfcut2_ref_prot.pdb\n"
    out += "".join(test)
    out += "cluster HEAVY kmeans clusters 93120 rms pairdist DISTS pairdistfile DISTANCE_MATRIX.nc\ngo\nquit\n"
    with open("cluster_test.in", "w") as outstream:
        outstream.write(out)

#-------------------- Second block END --------------------#

#-------------------- Third block START --------------------#

def _make_cluster_to(ref_path, triad_files, cluster_id):
    ref_prot = mda.Universe(ref_path)
    ref_atoms = get_pairfit_atoms(ref_prot)
    ref_com = ref_atoms.positions.mean(axis=0)
    cluster_codes = []
    outside_files = []
    for pf in triad_files:
        _f = "clusters/clu_{:0>2}_{}".format(cluster_id, os.path.basename(pf))
        if os.path.isfile(_f):
            cluster_codes.append(os.path.basename(pf)[:-4])
            continue
        # it_exists = False
        # if cluster_id <= 87:
        #     for _ni in range(1,88):
        #         _nf = "clusters/clu_{:0>2}_{}".format(_ni, os.path.basename(pf))
        #         it_exists |= os.path.isfile(_nf)
        # if it_exists:
        #     outside_files.append(pf)
        #     continue
        try:
            prot = mda.Universe(pf)
        except IndexError:
            print("Universe not working for file {}".format(pf))
            continue
        prot_to_move = get_pairfit_atoms(prot)
        if prot_to_move.positions.shape != (12,3):
            print("Error in atoms selected for file {}".format(pf))
            continue
        prot_com = prot_to_move.positions.mean(axis=0)
        r, rmsd = mdarot(prot_to_move.positions - prot_com,
                         ref_atoms.positions - ref_com)
        prot.atoms.positions = ((prot.atoms.positions-prot_com) @ r.T + ref_com)
        try:
            _prot = filter_atoms(prot)
        except IndexError:
            print("Error in filtering atoms for file {}".format(pf))
            continue
        if rmsd <= 1.0:
            _prot.atoms.write(_f)
            cluster_codes.append(os.path.basename(pf)[:-4])
        else:
            outside_files.append(pf)
        prot.trajectory.close()
        del prot, prot_to_move, prot_com
    _filtered_ref = filter_atoms(ref_prot)
    _rf = "clusters/clu_{:0>2}_{}".format(cluster_id, os.path.basename(ref_path))
    _filtered_ref.atoms.write(_rf)
    ref_prot.trajectory.close()
    return (cluster_codes, outside_files)

def _build_clusters(ref_path, triad_files, cluster_id, nproc=10):
    os.makedirs("clusters", exist_ok=True)
    batches = split_codes(triad_files, nproc)
    in_out_codes =[]
    codes_in =[]
    out_files =[]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        processing = []
        pool = mp.Pool(processes=nproc)
        for b in batches:
            processing.append(pool.apply_async(_make_cluster_to, args=(ref_path,b,cluster_id)))
        for p in processing:
            in_out_codes.append(p.get())
        pool.close()
    for cin,cout in in_out_codes:
        codes_in.extend(cin)
        out_files.extend(cout)
    return (codes_in, out_files)

def cluster_all_parallel():
    triad_files = [os.path.join("triads",f) for f in os.listdir("triads")]
    triad_files.sort()
    ref_path = "Tfcut2_ref_prot.pdb"
    clu = 1
    outlog = ""
    while len(triad_files) > 0:
        tstart = time.time()
        amount = len(triad_files)
        print("Processing {} files".format(amount))
        print("Reference file:", ref_path)
        clu_codes, triad_files = _build_clusters(ref_path, triad_files, clu, 20)
        triad_files.sort()
        if len(triad_files) > 0:
            ref_path = triad_files.pop(0)
        outlog += "Cluster {:0>2} ref {}: {}\n".format(clu, os.path.basename(ref_path), ",".join(clu_codes))
        print("Processed {} files in {} secs".format(amount, time.time()-tstart))
        print("\tCluster {:0>2} with {} pdbs".format(clu, len(clu_codes)))
        clu += 1
    with open("clusters_1A.log", "w") as outstream:
        outstream.write(outlog)

def make_pymol_clusters(logfile):
    _refs = []
    _c_ids = []
    _c_sizs = []
    with open(logfile, "r") as instream:
        for line in instream:
            if line.startswith("Reference"):
                chunks = line.split()
                ref = os.path.basename(chunks[2])
                _refs.append(ref)
            elif line.startswith("    Cluster"):
                chunks = line.split()
                clu_id = int(chunks[1])
                clu_size = int(chunks[3])
                _c_ids.append(clu_id)
                _c_sizs.append(clu_size)
    assert len(_refs) == len(_c_ids) == len(_c_sizs)
    _refs.pop(0)
    _c_ids.pop(0)
    _c_sizs.pop(0)
    pymscript = "load Tfcut2_ref_prot.pdb, Tfcut2\n"
    _pyalign = "pair_fit {CLU_OBJ}///SER/N, Tfcut2///SER/N, {CLU_OBJ}///SER/CA, Tfcut2///SER/CA, {CLU_OBJ}///SER/C, Tfcut2///SER/C, {CLU_OBJ}///SER/CB, Tfcut2///SER/CB\n"
    _debug = []
    for i in range(len(_refs)):
        _cf = "clusters/clu_{:0>2}_{}".format(_c_ids[i], _refs[i])
        _cn = "clu_{:0>2}_{}".format(_c_ids[i], _c_sizs[i])
        pymscript += "load {}, {}\n".format(_cf, _cn)
        pymscript += _pyalign.format(CLU_OBJ=_cn)
        _debug.append((_c_ids[i], _c_sizs[i]))
    pymscript += "care_color_HH all\n"
    pymscript += "hide cartoon, all\n"
    pymscript += "hide sticks, all\n"
    pymscript += "show sticks, Tfcut2\n"
    pymscript += "show lines, all\n"
    _debug.sort(key=lambda x: x[1])
    print(_debug)
    with open("cluster_representatives.pml", "w") as outstream:
        outstream.write(pymscript)


#-------------------- Third block END --------------------#

#-------------------- Fourth block START --------------------#



#-------------------- Fourth block END --------------------#


# build_triads_from_db_serial("04_search_max_5A_dist.json", dist1=3.5, dist2=4.0)
build_triads_from_db_parallel("04_search_max_5A_dist.json", dist1=3.5, dist2=4.0)
# rmsds = fit_triads_parallel("Tfcut2_ref_prot.pdb")
# make_pymol_groups(rmsds, "Tfcut2_acsite.pdb")
# make_cluster_input()
# cluster_all_parallel()
# make_pymol_clusters("clusters_dist_5A_at_1A.log")

# build_triads_from_db_parallel("search_3.5A_4A_singlechain_list.json")
# rmsds = fit_triads_parallel("Tfcut2_ref_prot.pdb")
# make_pymol_groups(rmsds, "Tfcut2_acsite.pdb")
# make_cluster_input()
# cluster_all_parallel()
# make_pymol_clusters("clusters_dist_5A_at_1A.log")
