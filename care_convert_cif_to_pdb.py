#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
#  Copyright 2025 Carlos Eduardo Sequeiros Borja <carseq@amu.edu.pl>
#  


import argparse
from os import path
from Bio.PDB.PDBIO import PDBIO
from Bio.PDB.MMCIFParser import MMCIFParser


def main(myargs):
    """ Main function """
    if not myargs.outfile:
        temp_id = ".".join(path.basename(myargs.infile).split(".")[:-1])
        myargs.outfile = temp_id + ".pdb"
    cifparser = MMCIFParser()
    structure = cifparser.get_structure(temp_id, myargs.infile)
    prot_io = PDBIO()
    prot_io.set_structure(structure)
    prot_io.save(myargs.outfile)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Converts a CIF file to PDB format."\
        " Uses the BioPython library")
    parser.add_argument("-i", "--infile", required=True, dest="infile",
        help="The cif format file to convert.")
    parser.add_argument("-o", "--outfile", required=False, dest="outfile",
        help="The name of the converted PDB file. If a name is not supplied, "\
        "the name of the input file will be used, only changing the extension."\
        "The output file will be in the same place that this script was called.")
    myargs = parser.parse_args()
    main(myargs)
