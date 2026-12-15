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
from collections import defaultdict
from MDAnalysis.analysis.align import rotation_matrix as mdarot


#-------------------- First block START --------------------#

def get_data_at_dists(database, dist1, dist2):
    new_db = defaultdict(list)
    valid = set()
    invalid = []
    for code in database.keys():
        if database[code] is None:
            invalid.append(code)
        else:
            _d = []
            for entry in database[code]:
                if entry[0]["dist"] <= dist1 and entry[3]["dist"] <= dist2:
                    _d.append(entry)
            if len(_d) == 0:
                invalid.append(code)
            else:
                new_db[code] = _d
                valid.add(code)
    valid = list(valid)
    valid.sort()
    invalid.sort()
    return new_db, valid, invalid

def _get_missing_triads(codes, database):
    if not os.path.isdir("02_triads"):
        return codes
    new_codes = []
    for code in codes:
        done_pdb = True
        for i,dist in enumerate(database[code]):
            pdbout = "02_triads/{}/{}_{}_{:0>2}.pdb".format(code[1:3], code, dist[0]["chain"], i+1)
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
        os.makedirs(os.path.join("02_triads",code[1:3]), exist_ok=True)
        outpath = "02_triads/{}/{}_{}_{:0>2}.pdb".format(code[1:3], code, dist[0]["chain"], i+1)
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
    gc.collect()

def build_triads_from_db_parallel(dbpath, dist1=5.0, dist2=5.0, nproc=10):
    with open(dbpath, "r") as instream:
        database = json.load(instream)
    new_db, valids, invalids = get_data_at_dists(database, dist1, dist2)
    # with open("test_new_db.json", "w") as outs:
    #     outs.write(json.dumps(new_db, indent=2))
    # return
    print("Total entries:", len(valids)+len(invalids))
    print("\tValid entries:", len(valids), "\tInvalid entries:", len(invalids))
    i = 0
    for c in valids:
        i += len(new_db[c])
    print("Total files at the end:", i)
    os.makedirs("02_triads", exist_ok=True)
    n_valids = _get_missing_triads(valids, new_db)
    batches = split_codes(n_valids, nproc)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        processing = []
        pool = mp.Pool(processes=nproc)
        for b in batches:
            processing.append(pool.apply_async(_export_triads, args=(b,new_db.copy())))
        for p in processing:
            p.get()
        pool.close()

def build_triads_from_db_serial(dbpath, dist1=5.0, dist2=5.0):
    with open(dbpath, "r") as instream:
        database = json.load(instream)
    new_db, valids, invalids = get_data_at_dists(database, dist1, dist2)
    print("Total entries:", len(valids)+len(invalids))
    print("\tValid entries:", len(valids), "\tInvalid entries:", len(invalids))
    i = 0
    for c in valids:
        i += len(new_db[c])
    print("Total files at the end:", i)
    os.makedirs("02_triads", exist_ok=True)
    n_valids = _get_missing_triads(valids, new_db)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _export_triads(valids, new_db)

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

def _triad_is_multipos(protein):
    ser_h = protein.select_atoms("resname SER")
    ser_h = ser_h.select_atoms("name N or name CA or name CB or name C or name O or name CB or name OG")
    his_h = protein.select_atoms("resname HIS")
    his_h = his_h.select_atoms("name N or name CA or name CB or name C or name O or name CB or name CG or name CD2 or name ND1 or name CE1 or name NE2")
    asp_h = protein.select_atoms("resname ASP")
    asp_h = asp_h.select_atoms("name N or name CA or name CB or name C or name O or name CB or name CG or name OD1 or name OD2")
    if ser_h.atoms.n_atoms != 6:
        return True
    if his_h.atoms.n_atoms != 10:
        return True
    if asp_h.atoms.n_atoms != 8:
        return True
    return False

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
        _f = os.path.join("03_aligned", os.path.basename(pf)[1:3], os.path.basename(pf))
        if os.path.isfile(_f):
            continue
        try:
            prot = mda.Universe(pf)
        except IndexError:
            print("IndexError in file {}".format(pf))
            continue
        if _triad_is_multipos(prot):
            print("File {} has multiple conformations in one residue, skipping".format(pf))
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
        os.makedirs(os.path.join("03_aligned", os.path.basename(pf)[1:3]), exist_ok=True)
        codes.append((os.path.basename(pf)[:-4]))
        rmsds.append((rmsd))
        _prot.atoms.write(_f)
        prot.trajectory.close()
        del prot, prot_to_move, prot_com
    ref_prot.trajectory.close()
    return (codes, rmsds)

def _get_all_files_from(inpath):
    data = [(p,s,f) for (p,s,f) in os.walk(inpath)]
    files = []
    for d in data[1:]:
        files.extend(d[-1])
    files = [os.path.join(data[0][0],f[1:3],f) for f in files]
    files.sort()
    return files

def fit_triads_parallel(ref_path, nproc=10):
    os.makedirs("03_aligned", exist_ok=True)
    # triad_files = [os.path.join("02_triads",f) for f in os.listdir("02_triads")]
    # triad_files.sort()
    triad_files = _get_all_files_from("02_triads")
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
    os.makedirs("03_aligned", exist_ok=True)
    # triad_files = [os.path.join("02_triads",f) for f in os.listdir("02_triads")]
    # triad_files.sort()
    triad_files = _get_all_files_from("02_triads")
    ref_prot = mda.Universe(ref_path)
    ref_atoms = get_pairfit_atoms(ref_prot)
    ref_com = ref_atoms.positions.mean(axis=0)
    codes = []
    rmsds = []
    # print("Ref:", ref_atoms.positions.shape)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for pf in triad_files:
            _f = os.path.join("03_aligned", os.path.basename(pf))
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

def make_cluster_input(kmeans=True):
    files = [os.path.join("03_aligned",f) for f in os.listdir("03_aligned")]
    test = ["trajin {}\n".format(f) for f in files]
    out = "parm Tfcut2_ref_prot.pdb\ntrajin Tfcut2_ref_prot.pdb\n"
    out += "".join(test)
    if kmeans:
        out += "cluster HEAVY kmeans clusters 100 rms pairdist DISTS pairdistfile DISTANCE_MATRIX.nc\ngo\nquit\n"
    else:
        out += "cluster HEAVY hieragglo epsilon 1.0 complete rms out TRIAD_CLUSTERS.txt summary TRIAD_CLUSTERS.summ info TRIAD_CLUSTERS.info clusterout TRIAD_CLUSTER singlerepout TRIAD_CLUSTERS.pdb singlerepfmt pdb pairdist TRIAD_CLUSTERS_DISTS pairdistfile TRIAD_CLUSTERS_DISTANCE_MATRIX.nc\ngo\nquit\n"
    with open("cluster_test.in", "w") as outstream:
        outstream.write(out)

#-------------------- Second block END --------------------#

#-------------------- Third block START --------------------#

def is_already_clustered(protfile):
    data = [(p,s,f) for (p,s,f) in os.walk("04_clusters")]
    allfiles = []
    for d in data[1:]:
        if protfile in set(d[-1]):
            return True, os.path.basename(d[0])
    return False, None

def _make_cluster_to(ref_path, triad_files, cluster_id, threshold):
    ref_prot = mda.Universe(ref_path)
    ref_atoms = get_pairfit_atoms(ref_prot)
    ref_com = ref_atoms.positions.mean(axis=0)
    cluster_codes = []
    outside_files = []
    for pf in triad_files:
        _f = "04_clusters/clu_{:0>2}/{}".format(cluster_id, os.path.basename(pf))
        to_check = is_already_clustered(pf)
        if to_check[0]:
            if to_check[1] == "clu_{:0>2}".format(cluster_id):
                cluster_codes.append(os.path.basename(pf)[:-4])
            continue
        # if os.path.isfile(_f):
        #     cluster_codes.append(os.path.basename(pf)[:-4])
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
        if rmsd <= threshold:
            os.makedirs("04_clusters/clu_{:0>2}".format(cluster_id), exist_ok=True)
            _prot.atoms.write(_f)
            cluster_codes.append(os.path.basename(pf)[:-4])
        else:
            outside_files.append(pf)
        prot.trajectory.close()
        del prot, prot_to_move, prot_com
    _filtered_ref = filter_atoms(ref_prot)
    if len(cluster_codes) == 0:
        _rf = "04_clusters/singletons/{}".format(os.path.basename(ref_path))
    else:
        _rf = "04_clusters/clu_{:0>2}/{}".format(cluster_id, os.path.basename(ref_path))
    _filtered_ref.atoms.write(_rf)
    ref_prot.trajectory.close()
    return (cluster_codes, outside_files)

def _build_cluster(ref_path, triad_files, cluster_id, nproc=10, threshold=1.0):
    os.makedirs("04_clusters/singletons", exist_ok=True)
    batches = split_codes(triad_files, nproc)
    in_out_codes = []
    codes_in = []
    out_files = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        processing = []
        pool = mp.Pool(processes=nproc)
        for b in batches:
            processing.append(pool.apply_async(_make_cluster_to, args=(ref_path,b,cluster_id,threshold)))
        for p in processing:
            in_out_codes.append(p.get())
        pool.close()
    for cin,cout in in_out_codes:
        codes_in.extend(cin)
        out_files.extend(cout)
    return (codes_in, out_files)

def cluster_all_parallel():
    triad_files = _get_all_files_from("03_aligned")
    triad_files.sort()
    triad_files.insert(0, "Tfcut2_ref_prot.pdb")
    clu = 1
    outlog = ""
    while len(triad_files) > 0:
        tstart = time.time()
        if len(triad_files) > 0:
            ref_path = triad_files.pop(0)
        amount = len(triad_files)
        print("Processing {} files".format(amount))
        print("Reference file:", ref_path)
        clu_codes, triad_files = _build_cluster(ref_path, triad_files, clu, 20)
        triad_files.sort()
        if len(clu_codes) == 0:
            print("File {} is a singleton, not creating a new cluster from it\n".format(ref_path))
            outlog += "Singleton {}\n".format(ref_path)
        else:
            outlog += "Cluster {:0>2} ref {}: ".format(clu, os.path.basename(ref_path))
            outlog += "{}\n".format(",".join(clu_codes))
            print("\tCluster {:0>2} with {} pdbs".format(clu, len(clu_codes)))
            clu += 1
        print("Processed {} files in {} secs\n".format(amount, time.time()-tstart))
    with open("clusters_1A.log", "w") as outstream:
        outstream.write(outlog)

def _make_cluster_traj(clu_files, out_path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clu = mda.Universe(topology=clu_files[0])
        with mda.Writer(out_path, n_atoms=clu.atoms.n_atoms, multiframe=True) as writer:
            for cf in clu_files:
                _clu = mda.Universe(cf)
                writer.write(_clu.atoms)

def make_pymol_clusters(logfile, threshold=500):
    pymscript = ""
    _pyalign = "pair_fit {CLU_OBJ}///SER/N and state 1, {CLU_REF}///SER/N and state 1, {CLU_OBJ}///SER/CA and state 1, {CLU_REF}///SER/CA and state 1, {CLU_OBJ}///SER/C and state 1, {CLU_REF}///SER/C and state 1, {CLU_OBJ}///SER/CB and state 1, {CLU_REF}///SER/CB and state 1\n"
    data = []
    with open(logfile, "r") as instream:
        for line in instream:
            if line.startswith("Singleton"):
                continue
            chunks = line.split()
            cluster_id = int(chunks[1])
            ref = os.path.basename(chunks[3][:-1])
            elems = chunks[4].split(",")
            elems = [e+".pdb" for e in elems]
            elems.insert(0, ref)
            elems = ["04_clusters/clu_{:0>2}/{}".format(cluster_id, e) for e in elems]
            data.append(elems)
    refname = "clu_01_{}".format(len(data[0]))
    for i,elems in enumerate(data):
        if len(elems) >= threshold:
            _cf = "cluster_{:0>2}_{}.pdb".format(i+1, len(elems))
            if not os.path.isfile(_cf):
                _make_cluster_traj(elems, _cf)
            _cn = "clu_{:0>2}_{}".format(i+1, len(elems))
            pymscript += "load {}, {}\n".format(_cf, _cn)
            pymscript += _pyalign.format(CLU_OBJ=_cn, CLU_REF=refname)
    pymscript += "care_color_HH all\n"
    pymscript += "hide cartoon, all\n"
    pymscript += "hide sticks, all\n"
    pymscript += "show sticks, {}\n".format(refname)
    pymscript += "show lines, all\n"
    with open("04_cluster_representatives.pml", "w") as outstream:
        outstream.write(pymscript)

def make_pymol_singletons(logfile, ref_path="Tfcut2_ref_prot.pdb"):
    pymscript = "load {}, {}\n".format(ref_path, ref_path[:-4])
    _pyalign = "pair_fit {CLU_OBJ}///SER/N and state 1, {CLU_REF}///SER/N and state 1, {CLU_OBJ}///SER/CA and state 1, {CLU_REF}///SER/CA and state 1, {CLU_OBJ}///SER/C and state 1, {CLU_REF}///SER/C and state 1, {CLU_OBJ}///SER/CB and state 1, {CLU_REF}///SER/CB and state 1\n"
    pdbfiles = []
    with open(logfile, "r") as instream:
        for line in instream:
            if line.startswith("Singleton"):
                chunks = line.split()
                sing = os.path.basename(chunks[1])
                pdbfiles.append("04_clusters/singletons/{}".format(sing))
    for f in pdbfiles:
        _sn = os.path.basename(f)[:-4]
        pymscript += "load {}, {}\n".format(f, _sn)
        pymscript += _pyalign.format(CLU_OBJ=_sn, CLU_REF=ref_path[:-4])
    pymscript += "care_color_HH all\n"
    pymscript += "hide cartoon, all\n"
    pymscript += "hide sticks, all\n"
    pymscript += "show sticks, {}\n".format(ref_path[:-4])
    pymscript += "show lines, all\n"
    with open("04_singletons.pml", "w") as outstream:
        outstream.write(pymscript)

#-------------------- Third block END --------------------#



# build_triads_from_db_serial("01_search_max_5A_dist.json", dist1=3.0, dist2=3.3)
# build_triads_from_db_parallel("01_search_max_5A_dist.json", dist1=3.0, dist2=3.3, nproc=20)

# rmsds = fit_triads_parallel("Tfcut2_ref_prot.pdb", 20)
# make_pymol_groups(rmsds, "Tfcut2_acsite.pdb")
# make_cluster_input(False)

# cluster_all_parallel()
# make_pymol_clusters("clusters_1A.log", 10)
# make_pymol_singletons("clusters_1A.log")


# with open("01_search_max_5A_dist.json", "r") as instream:
#     database = json.load(instream)
# new_db, valids, invalids = get_data_at_dists(database, 3.0, 3.3)
# print(len(valids))