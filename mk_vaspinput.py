#!/usr/bin/env python3
#  © 2026. Triad National Security, LLC. All rights reserved.
# This program was produced under U.S. Government contract 89233218CNA000001 for Los Alamos National Laboratory (LANL), 
# which is operated by Triad National Security, LLC for the U.S. Department of Energy/National Nuclear Security Administration.
# All rights in the program are reserved by Triad National Security, LLC, and the U.S. Department of Energy/National Nuclear
# Security Administration. The Government is granted for itself and others acting on its behalf a nonexclusive, paid-up,
# irrevocable worldwide license in this material to reproduce, prepare. derivative works, distribute copies to the public,
# perform publicly and display publicly, and to permit others to do so.
'''
Author: Daniel N. Blaschke
generates input and submission script files for VASP to compute elastic constants
Date: April 11, 2019 - July 13, 2021
2023-10-12 bugfix: move code reading POTCAR into __main__ part
2024-04-30: compatibility update for PyDislocDyn >=1.2.9
2025-06-16: minor code cleanup
'''
#################################
import os
import sys
from shutil import copyfile
import argparse
import numpy as np
import sympy as sp
## workaround for spyder's runfile() command when cwd is somewhere else:
dir_path = os.path.dirname(os.path.realpath(__file__))
sys.path.append(dir_path)
##
# assert sys.version_info >= (3,9) ## make sure we are running a recent version of python 3
#################################
## if lattice_type=hcp, lattice constants a and c are the 1st and 2nd element of array ac, TODO: implement hcp
T = 300 ## temperature in Kelvin, might be overwritten by value in INCAR if that file exists
lattice_type = 'fcc'
n_unitcell = {'fcc':4, 'bcc':2, 'hcp':6}
n_cell = 4 ## number of unit cells per direction in space
n_atoms = n_unitcell[lattice_type]*n_cell**3 ## 4 atoms per unit cell in an fcc lattice, 4**3=64 units cells, 256 atoms total
N_defs_sym = 10 # number of deformations for symmetric types for POSCAR

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('-lattice_type','--lattice_type',type=str)
parser.add_argument('-n_cell','--n_cell',type=int,help="number of unit cells per direction in space")
parser.add_argument('-N_defs_sym','--N_defs_sym',type=int,help='number of deformations for symmetric types for POSCAR')
parser.add_argument('-T','--T',type=int,help='temperature in Kelvin, might be overwritten by value in INCAR if that file exists in the cwd')
args = parser.parse_args()

defs_sym = np.round(np.arange(N_defs_sym)/200 + 0.005,3)
defs = set(defs_sym).union(set(-defs_sym))
defs_bulk = sorted([0.01,0.02,0.03,-0.01,-0.02,-0.03,-0.06,-0.09,0.005,0.015,0.025,-0.005,-0.015,-0.025,-0.05,-0.08])

## default INCAR parameters for VASP, will be overwritten if an INCAR file is found
incar = {'EDIFF': '1E-3',
         'IALGO': '48',
         'IBRION': '0',
         'ISIF': '2',
         'ISMEAR': '-1',
         'ISTART': '0',
         'LCHARG': '.FALSE.',
         'LREAL': 'A',
         'LWAVE': '.FALSE.',
         'MAXMIX': '96',
         'NBANDS': '1550',
         'NBLOCK': '1',
         'NELMIN': '2',
         'NPAR': '12',
         'NSIM': '4',
         'NSW': '2500',
         'NWRITE': '0',
         'POTIM': '1.0',
         'PREC': 'High',
         'SIGMA': '0.2',
         'SMASS': '-1'}
 
incar['TEBEG'] = str(T)

def readincar(fname):
    '''read an INCAR file and return a dictionary of all keys/values defined therein'''
    with open(fname, encoding="utf8") as incarfile:
        lines = list(line.rstrip().split('=') for line in incarfile)
        incar = {}
        for line in lines:
            if len(line) == 2:
                ## create incar as a dictionary, for this purpose remove white space and comments from keys/values
                incar[(line[0]).rstrip()] = ((line[1]).lstrip().split('#')[0]).rstrip()
    return incar

def mkfcclattice(n_cell):
    '''define fcc lattice with n_cell**3 unit cells'''
    n_atoms = 4*n_cell**3
    out = np.zeros((n_atoms,3))
    ## first populate the corners (accounts for n_cell**3 atoms):
    n = 0
    for i in range(n_cell):
        for j in range(n_cell):
            for k in range(n_cell):
                out[n,0] = j
                out[n,1] = k
                out[n,2] = i
                n += 1
    ## then repeat for each of the 3 faces
    for i in range(n_cell):
        for j in range(n_cell):
            for k in range(n_cell):
                out[n,0] = j + 0.5
                out[n,1] = k
                out[n,2] = i + 0.5
                n += 1
    for i in range(n_cell):
        for j in range(n_cell):
            for k in range(n_cell):
                out[n,0] = j + 0.5
                out[n,1] = k + 0.5
                out[n,2] = i
                n += 1
    for i in range(n_cell):
        for j in range(n_cell):
            for k in range(n_cell):
                out[n,0] = j
                out[n,1] = k + 0.5
                out[n,2] = i + 0.5
                n += 1
    ## return normalized by n_cell:
    return out/n_cell

def mkbcclattice(n_cell):
    '''define bcc lattice with n_cell**3 unit cells'''
    n_atoms = 2*n_cell**3
    out = np.zeros((n_atoms,3))
    ## first populate the corners (accounts for n_cell**3 atoms):
    n = 0
    for i in range(n_cell):
        for j in range(n_cell):
            for k in range(n_cell):
                out[n,0] = j
                out[n,1] = k
                out[n,2] = i
                n += 1
    ## then repeat for atom in the center
    for i in range(n_cell):
        for j in range(n_cell):
            for k in range(n_cell):
                out[n,0] = j + 0.5
                out[n,1] = k + 0.5
                out[n,2] = i + 0.5
                n += 1
    ## return normalized by n_cell:
    return out/n_cell
    

lattice = {}
if lattice_type == 'fcc':
    lattice['fcc'] = mkfcclattice(n_cell)
elif lattice_type == 'bcc':
    lattice['bcc'] = mkbcclattice(n_cell)
else:
    raise ValueError(f"Error: lattice_type '{lattice_type}' not implemented!")

### next we must define our deformations:
delta = np.diag((1.,1.,1.))
alpha = {}
alpha['ref'] = delta ## for undeformed lattice

def generate_alpha(a1=0.,a2=0.,a3=0.,a4=0.,a5=0.,a6=0.,preserve_volume=True):
    '''generates a symmetric deformation matrix for use in POSCAR'''
    alpha = np.diag([1+a1,1+a2,1+a3]) + np.array([[0,a6,a5],[a6,0,a4],[a5,a4,0]])
    if not preserve_volume:
        det = 1 ## don't rescale by det, allowing alpha to not be volume preserving
    else:
        det = float(sp.det(sp.Matrix(alpha)))**(1/3)
    return alpha/det


try:
    from pydislocdyn import strain_poly
    print("found PyDislocDyn; you may use the strain_poly class to compute polynomials for each type of deformation\n")
    deformation = {}
        
except (ImportError, TypeError):
    print("Hint: download 'https://github.com/dblaschke-LANL/PyDislocDyn/' (version 1.2.9 or higher) to compute polynomials for each type of deformation.\n")
    deformation = deformations = None
    epsilon = presvol = {}

## rescale (for Bulk Modulus and (c111 + 6*c112 + 2*c123)):
for x in defs_bulk:
    alpha['bulk'+str(x)] = generate_alpha(a1=x,a2=x,a3=x,preserve_volume=False)

for x in defs:
    ## VOLUME PRESERVING:
    
    ## Deformation for cprime and (c111 - 3*c112 + 2*c123):
    # alpha['cpr'+str(x)] = generate_alpha(a1=x,a2=x,preserve_volume=True)
    ## or equivalently (just nicer numbers, and coincides with literature):
    alpha['cpr'+str(x)] = generate_alpha(a1=x,a2=x,a3=1/(1+x)**2-1,preserve_volume=True)
    
    ## Deformation for c44 and c456 (=df12), i.e. 8*c456*x**3 + 6*c44*x**2 + 6*c44*x**3 + O(x**4):
    alpha['c44'+str(x)] = generate_alpha(a4=x,a5=x,a6=x,preserve_volume=True)
    
    ## Deformation for (c144 - c166) (=df13), i.e. x**2*(c11 - c12 + 4.0*c44) + x**3*(-0.5*c11 + 0.5*c12 - 2*c44) + 2*x**3*(c144 - c166) + O(x**4):
    alpha['TOEC46'+str(x)] = generate_alpha(a2=x,a3=-x,a4=x,a5=x,preserve_volume=True)
    
    ## NOT VOLUME PRESERVING:
    
    ## Deformation for (c111), i.e. x**2*0.5*c11 + x**3*0.5*c11 + x**3*c111/6 + O(x**4):
    alpha['TOEC1'+str(x)] = generate_alpha(a1=x,preserve_volume=False)
    
    ## Deformation for (c111), i.e. x**2*(c11 + c12 + 2*c44) + x**3*(1.5*c11 + 2.5*c12 + 2*c44) + x**3*(c111/3 + c112 + 2*c144 + 2*c166) + O(x**4):
    alpha['TOEC6'+str(x)] = generate_alpha(a1=x,a2=x,a4=x,preserve_volume=False)

## symmetric (volume preserving) deformations (only give SOEC):
for x in defs_sym:
    ## x**2*(c11 - c12) + O(x**4) = x**2 cpr/2 + O(x**4):
    alpha['cprsym'+str(x)] = generate_alpha(a1=x,a2=-x,a3=1/(1-x**2)-1,preserve_volume=True)
    ## 2.0*c44*x**2 + O(x**4):
    alpha['c44sym'+str(x)] = generate_alpha(a6=x,a3=1/(1-x**2)-1,preserve_volume=True)
    ### setting a3 in the two defs. above is not stricktly necessary if option preserve_volume=True is passed, but including it
    ### ensures we preserve volume independent of option preserve_volume and leads to nicer numbers which coincide with the literature

## symbolic versions of alpha:
if deformation is not None:
    y = sp.symbols('y')
    deformations = strain_poly(y=y,sym=lattice_type)
    epsilon = {'bulk':[y,y,y,0,0,0],'cpr':[y,y,1/(1+y)**2-1,0,0,0],'c44':[0,0,0,y,y,y],'TOEC46':[0,y,-y,y,y,0],
               'TOEC1':[y,0,0,0,0,0],'TOEC6':[y,y,0,y,0,0],'cprsym':[y,-y,1/(1-y**2)-1,0,0,0],'c44sym':[0,0,1/(1-y**2)-1,0,0,y]}
    presvol = {'bulk':False,'cpr':True,'c44':True,'TOEC46':True,'TOEC1':False,'TOEC6':False,'cprsym':True,'c44sym':True}
    for key,val in epsilon.items():
        deformation[key] = deformations.generate_alpha(val,preserve_volume=presvol[key])
                   
######### skip writing to disk if we're loaded as a module:
if __name__ == '__main__':
    # determine which metal we are computing from POTCAR
    with open('POTCAR', encoding="utf8") as potcarfile:
        metal = potcarfile.readline().rstrip().split()[1][:2]
    print(f"reading POTCAR: found metal = '{metal}'")
    if len(sys.argv) == 2:
        ## read lattice constant if user provided one on the commandline
        ac = float(sys.argv[1])
        print(f"setting lattice constant to user provided value of a = {ac} A")
    else:
        try:
            ac = float(input("Please enter the lattice constant in Angstroem: "))
        except ValueError:
            print(f"Usage: {sys.argv[0]} lattice constant in Angstroem (i.e. argument must be a float)\n"
                  "aborting.")
            sys.exit()
    
    # read our sample incar if it exists or use predefined dictionary below:
    try:
        incar = readincar('INCAR')
        print(f"found INCAR: temperature = {incar['TEBEG']}")
        if metal not in incar['System']:
            print(f"Warning: INCAR file refers to a different metal than POTCAR, continuing with metal='{metal}'")
    except FileNotFoundError:
        print("warning: no INCAR file found, using default values")
        print(f"temperature = {incar['TEBEG']}")
    
    incar['System'] = metal+" project"
     
    ## POSCAR parameters for VASP:
    poscarcomment = f"{metal}, {lattice_type}, a = {ac} A, {n_atoms} atoms"
    
    ## generate submission scripts for vasp and slurm, assuming a generic submission script file "RUN_SCRIPT" is already present
    with open("submitjobs_all","w", encoding="utf8") as jobfile:
        jobfile.write("#!/bin/sh\n")
        for alphakey in sorted(alpha.keys()):
            jobfile.write(f"\necho \"submitting {alphakey}\"\n")
            jobfile.write(f"sbatch -J {alphakey} --chdir={alphakey} RUN_SCRIPT\n")
            
    def writesubmissionscript(keyword,notin=None):
        '''writes the slurm submission script for running a VASP job on a cluster'''
        with open(f"submitjobs_{keyword}","w", encoding="utf8") as jobfile:
            jobfile.write("#!/bin/sh\n")
            subkeys = [key for key in alpha if (keyword in key) or (keyword in key.lower()) or (keyword in key.upper())]
            if notin is not None:
                subkeys = [key for key in subkeys if (notin not in key) and (notin not in key.lower()) and (notin not in key.upper())]
            for alphakey in sorted(subkeys):
                jobfile.write(f"\necho \"submitting {alphakey}\"\n")
                jobfile.write(f"sbatch -J {alphakey} --chdir={alphakey} RUN_SCRIPT\n")
    
    for X in ['ref', 'bulk', 'cpr', 'c44', 'TOEC46', 'TOEC1', 'TOEC6']:
        writesubmissionscript(X,'sym')
    for X in ['cprsym', 'c44sym']:
        writesubmissionscript(X)
            
    ## generate script to prepare for follow-up vasp runs:
    ## must be called before archive!!! (i.e. we expect OUTCAR to be present, not OUTCAR.xz, TODO: maybe support this also...)
    with open("add_run","w", encoding="utf8") as jobfile:
        jobfile.write("#!/bin/sh\n\n")
        jobfile.write("if [ \"$1\" = \"\" ]; then \n")
        jobfile.write(" echo \"ERROR: expected one argument\"\n exit 1\nfi\n\n")
        jobfile.write("for folder in `ls -d $1*`\ndo\n")
        jobfile.write("\tcd $folder\n\t# find out how many OUTCAR files are already present\n")
        jobfile.write("\tk=`ls OUTCAR* |wc -l`\n\tmv OUTCAR OUTCAR_$k\n\tcp POSCAR POSCAR_$k\n\tcp CONTCAR POSCAR\n\tcd ..\n")
        jobfile.write("done\n")
    
    ## generate script to archive/unarchive large vasprun.xml, XDATCAR, and OUTCAR files:
    with open("archive.sh","w", encoding="utf8") as jobfile:
        jobfile.write("#!/bin/sh\n")
        for alphakey in sorted(alpha.keys()):
            jobfile.write(f"\n if cd {alphakey}; then\n")
            jobfile.write("xz vasprun.xml\n")
            jobfile.write("xz XDATCAR\n")
            jobfile.write("xz OUTCAR*\n")
            jobfile.write("cd ..\n fi\n")
    
    with open("unarchive.sh","w", encoding="utf8") as jobfile:
        jobfile.write("#!/bin/sh\n")
        for alphakey in sorted(alpha.keys()):
            jobfile.write(f"\n if cd {alphakey}; then\n")
            jobfile.write("unxz vasprun.xml.xz\n")
            jobfile.write("unxz XDATCAR.xz\n")
            jobfile.write("unxz OUTCAR*.xz\n")
            jobfile.write("cd ..\n fi\n")
    
    ## write INCAR and POSCAR to all subfolders, then copy POTCAR and KPOINTS to all subfolders
    for alphakey in alpha:
        if not os.path.exists(alphakey):
            os.mkdir(alphakey)
        os.chdir(alphakey)
        
        with open("INCAR","w", encoding="utf8") as incarfile:
            incarfile.write(f"System = {incar['System']}\n\n")
            for key in sorted(incar.keys()):
                if key != 'System':
                    incarfile.write(f"{key} = {incar[key]}\n")
        
        ###################################################
        
        with open("POSCAR","w", encoding="utf8") as poscarfile:
            poscarfile.write(poscarcomment)
            poscarfile.write(f"\n   {n_unitcell[lattice_type]*ac}\n")
            calpha = alpha[alphakey]
            for i in range(len(calpha)):
                poscarfile.write(f"    {calpha[i,0]}   {calpha[i,1]}   {calpha[i,2]}\n")
            poscarfile.write(f"   {n_atoms}\n")
            poscarfile.write("Direct\n")
            clattice = lattice[lattice_type] ## current lattice
            for i in range(len(clattice)):
                poscarfile.write(f"    {clattice[i,0]}   {clattice[i,1]}   {clattice[i,2]}\n")
            
        os.chdir("..")
        
        copyfile("POTCAR",alphakey+"/POTCAR")
        try:
            copyfile("KPOINTS",alphakey+"/KPOINTS")
        except FileNotFoundError:
            with open(alphakey+"/KPOINTS","w", encoding="utf8") as kpointsfile:
                kpointsfile.write("Automatic mesh\n 0\n")
                kpointsfile.write("Gamma\n 1 1 1\n 0 0 0\n\n")
            if alphakey == 'ref':
                print("warning: no KPOINTS file found, using default values")
