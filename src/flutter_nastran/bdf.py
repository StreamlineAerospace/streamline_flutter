
import numpy as np
from flutter_nastran import stdatm1976 as atm 
from pyNastran.bdf.bdf import BDF
from datetime import datetime
import shutil
import math
import os

"""
Copyright (C) <2026>, Streamline Aerospace. All rights reserved.
module contains functions for generating NASTRAN .bdf files for SOL 145 flutter analysis
"""


def flutter_card(
        altitude_ft:float, 
        Mach_sweep:list, 
        freq_interval_Hz:list, 
        reference_chord:float, 
        output_dir:str, 
        complex_mode_output:bool=False,
        base_speed_unit:str="in/sec",
        supaero:str="CPM") -> str: 
    """Generates a NASTRAN .bdf file containing commands and parameters for SOL 145 flutter sweep.
    Generates distinct FLUTTER/FLFACT cards for each Mach number to support DMIG subcases.
    """
    assert base_speed_unit in ["in/sec", "m/sec"]

    if complex_mode_output: 
        assert np.size(Mach_sweep) == 1

    # Calculate velocity in in/sec 
    a_ft_s = atm.sonic_speed(h_ft=altitude_ft)
    a = a_ft_s * 12 #! units
    a_unit = "in/sec"

    rho = 0.000578704 * atm.air_density(h_ft=altitude_ft) #! units 
    rho_ref = 0.000578704 * atm.air_density(h_ft=0)
    dens_unit = "slinch/in^3"
    dens_factor = rho/rho_ref

    if base_speed_unit == "m/sec":
            a = a*0.0254 #convert from in to m
            rho = 515.379*(rho/0.000578704)#convert to kg/m^3
            rho_ref = 515.379*(rho_ref/0.000578704)
            dens_unit = "kg/m^3"
            a_unit = "m/s"

    print(f"Generating Flutter Card with Base Speed Unit: {base_speed_unit}")
    
    # Pre-calculate velocity bounds for each mach number based on frequency intervals
    freq_red_min_Hz = []
    freq_red_max_Hz = []
    velocities = []
    
    for m in Mach_sweep:
        v = m * a
        velocities.append(v)
        freq_red_min_Hz.append(min(freq_interval_Hz) * math.pi * reference_chord / v)
        freq_red_max_Hz.append(max(freq_interval_Hz) * math.pi * reference_chord / v)
    
    model = BDF(debug=False, log=None)

    # Custom Header Comment
    header_comment = f"""$=======================================================================
$Flutter Solution Data:          {int(altitude_ft/1000)}kft - KEAS Sweep
$=======================================================================
$
$Altitude:             {altitude_ft:,.0f} ft
$Air density:          {rho:.3E} {dens_unit}
$Speed of sound:       {a:,.1f} {a_unit}
$
$-----------------------------------------------------------------------
$Input deck created:   {datetime.now().strftime('%d-%b-%y')}
$-----------------------------------------------------------------------"""

    # -------------------------------------------------------------------------
    # PARAM & AERO entries
    # -------------------------------------------------------------------------
    model.add_param("VREF", [a], comment="Convert flutter output velocities to Mach number")
    model.add_param("SUPAERO", [supaero], comment=f"Use the {supaero} method for supersonic conditions")
    if complex_mode_output:
        model.add_param("OPPHIPA", [0], comment="Output mode shapes to check spline interpolation")

    model.add_aero(
        cref=float(reference_chord),
        rho_ref=rho_ref,
        velocity=None,
        acsid=0,
        sym_xz=0,
        sym_xy=0,
        comment="Aerodynamic physical data",
    )

    dens_sid = 1001
    model.add_flfact(dens_sid, [round(dens_factor, 3)], comment="Density ratios for flutter solutions")

    # -------------------------------------------------------------------------
    # Generate Subcase-Specific FLUTTER & FLFACT entries
    # -------------------------------------------------------------------------
    for i, m in enumerate(Mach_sweep):
        # Create a unique ID for each Mach number (e.g., Mach 0.3 -> 1030)
        fmethod_id = 1000 + int(round(m * 100))
        mach_sid = fmethod_id + 1
        veloc_sid = fmethod_id + 2
        
        mach_factor = round(m, 4)
        
        # Generate a narrow velocity band around the matched point velocity
        v_base = velocities[i]
        v_band = [v_base]
        # Example narrow band: 0.8x to 1.2x matched velocity
        if complex_mode_output:
            v_band = [-v for v in v_band]
            
        veloc_factors = [round(v, 1) for v in v_band]

        model.add_flutter(
            sid=fmethod_id,
            method="PKNL",
            density=dens_sid,
            mach=mach_sid,
            reduced_freq_velocity=veloc_sid,
            comment=f"Flutter solution data for Mach {mach_factor}",
        )
        
        model.add_flfact(mach_sid, [mach_factor])
        model.add_flfact(veloc_sid, veloc_factors)
        
        # MKAERO1 entries (Global)
        k_scaled = np.logspace(np.log10(freq_red_min_Hz[i]), np.log10(freq_red_max_Hz[i]), num=8)
        model.add_mkaero1(machs=[mach_factor], reduced_freqs=k_scaled)

    # -------------------------------------------------------------------------
    # Write Out 
    # -------------------------------------------------------------------------
    output_path = f"{output_dir}/flutter_{int(altitude_ft/1000)}kft"
    if complex_mode_output: 
        output_path += "_complex"
    output_path += ".bdf"

    model.write_bdf(output_path, size=8, is_double=False)
    
    with open(output_path, "r") as f:
        deck_lines = [line for line in f if not line.strip().startswith("$pyNastran")]
    with open(output_path, "w") as f:
        f.write(header_comment + "\n" + "".join(deck_lines))

    return output_path


def generate_sol145_master_bdf(
        flutter_card_path:str, 
        struct_card_path:str, 
        aero_card_path:str, 
        output_dir:str, 
        spc_id:int, 
        base_title:str,
        mach_list:list,  
        max_freq_Hz:float, 
        min_freq_Hz:float=None, 
        complex_mode_output:bool=False, 
        aerosymflag:str="SYMMETRIC",
        wtmass=0.00259,) -> str:
    """Generates a master run .bdf file for SOL 145 flutter analysis.
    Adds subcase blocks if mach_list is provided to support DMIG matching.
    """
    fid = 1000 
    flutter_card_name = flutter_card_path.split("/")[-1]
    title = struct_card_path.split("/")[-1]
    title = title.split("_STRUCT")[0]
    output_file = f"{output_dir}/xRUN_{title}_{flutter_card_name.split('.')[0]}.bdf"
 
    pre_bulk_lines = ["INIT MASTER(S)\n",
                        "NASTRAN SYSTEM(442)=-1,SYSTEM(319)=1\n",
                        "SOL 145\n",
                        "TIME 10000\n",
                        "$DIAG 12\n", 
                        "GEOMCHECK, NONE\n",
                        "CEND\n",
                        f"    TITLE = {base_title}\n",
                        "    ECHO = NONE\n",
                        f"    METHOD = {fid}\n",
                        f"    AESYMXZ = {aerosymflag}\n",
                        f"    SPC={spc_id}\n"]
    
    if complex_mode_output: 
        pre_bulk_lines.append("    DISP=ALL\n")

    # If no explicit mach list is passed, write the global FMETHOD parameter
    if mach_list is None:
        pre_bulk_lines.insert(-2, "    FMETHOD = 1000\n")
    # If mach list is passed, define separate subcases for DMIG mapping
    else:
        for idx, mach in enumerate(mach_list):
            fmethod_id = 1000 + int(round(mach * 100))
            pre_bulk_lines.append(f"\nSUBCASE {idx + 1}\n")
            pre_bulk_lines.append(f"    LABEL = Mach {mach:.3f} Matched Point\n")
            pre_bulk_lines.append(f"    FMETHOD = {fmethod_id}\n")

    pre_bulk_lines.append("\nBEGIN BULK\n")

    model = BDF(debug=False, log=None)
    model.add_param("POST", [-1])
    model.add_param("OGEOM", ["NO"])
    model.add_param("AUTOSPC", ["NO"])
    model.add_param("AUTOSPRT", ["NO"])
    if wtmass is not None: 
        print(f"Applying Parameter: WTMASS ({wtmass})")
        model.add_param("WTMASS", [wtmass]) #! units

    if min_freq_Hz is not None: 
        model.add_param("LFREQ", [min_freq_Hz])

    model.add_eigrl(
        sid=fid,
        v1=min_freq_Hz,
        v2=float(max_freq_Hz),
        msglvl=0,
        norm="MASS",
    )

    temp_bulk_path = output_file + ".tmp"
    model.write_bdf(temp_bulk_path, size=8, is_double=False)

    with open(temp_bulk_path, "r") as f:
        bulk_cards = [line for line in f if not line.strip().startswith("$pyNastran") and not line.strip().startswith("ENDDATA")]

    if os.path.exists(temp_bulk_path):
        os.remove(temp_bulk_path)

    include_section = (
        "$\n"
        "$Structural Model\n"
        f"INCLUDE '{struct_card_path.split('/')[-1]}'\n"
        "$\n"
        "$Aero Model\n"
        f"INCLUDE '{aero_card_path.split('/')[-1]}'\n"
        "$\n"
        "$Flutter Card   \n"
        f"INCLUDE '{flutter_card_path.split('/')[-1]}'\n"
        "$\n"
        "ENDDATA\n")

    with open(output_file, "w") as f:
        [f.write(line) for line in pre_bulk_lines]
        f.writelines(bulk_cards)
        f.write(include_section)

    return output_file


def generate_sol107_master_bdf(
    struct_card_path: str,
    output_dir: str,
    spc_id: int,
    base_title: str,
    num_roots: int = 4,
    wtmass: float = 0.00259,
    DMIG: dict = None
) -> str:
    """
    Generates a master run .bdf file for NX Nastran 8.5 SOL 107 (Direct Complex Eigenvalue) analysis.

    Args:
        struct_card_path (str): Path to the structural .bdf file.
        output_dir (str): Directory where output .bdf files will be saved.
        spc_id (int): SPC constraint set ID.
        base_title (str): Title for the Case Control deck.
        num_roots (int): Number of complex eigenvalues (ND) to extract.
        wtmass (float): Weight-to-mass conversion factor (PARAM,WTMASS).
        DMIG (dict, optional): Dictionary specifying a DMIG matrix to apply, formatted as:
            {
                "matrix": {(row_dof, col_dof): float_val, ...},
                "grid_id": int
            }
            Assumes the target GRID in struct_card_path already has the desired CD
            (displacement coordinate system) assigned.

    Returns:
        str: Path to the generated master SOL 107 .bdf file.
    """
    os.makedirs(output_dir, exist_ok=True)

    struct_name = os.path.basename(struct_card_path)
    title = struct_name.split("_STRUCT")[0]
    if title.endswith(".bdf"):
        title = os.path.splitext(title)[0]

    # Ensure the structural BDF is present in output_dir so the relative INCLUDE resolves cleanly
    dest_struct_path = os.path.join(output_dir, struct_name)
    if os.path.abspath(struct_card_path) != os.path.abspath(dest_struct_path):
        shutil.copy2(struct_card_path, dest_struct_path)

    has_dmig = DMIG is not None and bool(DMIG.get("matrix"))
    suffix = "_GYRO" if has_dmig else ""
    output_file = os.path.join(output_dir, f"xRUN_{title}_SOL107{suffix}.bdf")

    # 1. Build Executive & Case Control Deck (NX Nastran 8.5 SOL 107 safe)
    pre_bulk_lines = [
        "INIT MASTER(S)\n",
        "NASTRAN SYSTEM(442)=-1,SYSTEM(319)=1\n",
        "SOL 107\n",
        "TIME 10000\n",
        "GEOMCHECK, NONE\n",
        "CEND\n",
        f"    TITLE = {base_title}\n",
        "    ECHO = NONE\n",
        "    CMETHOD = 10\n",
        f"    SPC = {spc_id}\n",
        "    VECTOR(PRINT) = ALL\n",
    ]

    if has_dmig:
        pre_bulk_lines.append("    B2PP = BGYRO\n")

    pre_bulk_lines.append("\nBEGIN BULK\n")

    # 2. Format Bulk Data Parameters, EIGC, and optional DMIG via pyNastran
    model = BDF(debug=False, log=None)
    model.add_param("OGEOM", ["NO"])
    model.add_param("AUTOSPC", ["YES"])
    model.add_param("AUTOSPRT", ["NO"])
    if wtmass is not None:
        model.add_param("WTMASS", [wtmass])

    model.add_eigc(
        sid=10,
        method="CLAN",
        neigenvalues=num_roots,
        norm="MAX",
        grid=None,
        component=None,
        epsilon=None
    )

    if has_dmig:
        hub_grid_id = int(DMIG["grid_id"])
        matrix_dict = DMIG["matrix"]

        gcj, gci, real_vals = [], [], []
        for (r, c), val in matrix_dict.items():
            if abs(val) > 1e-12:
                gcj.append((hub_grid_id, int(c)))
                gci.append((hub_grid_id, int(r)))
                real_vals.append(float(val))

        if real_vals:
            model.add_dmig(
                name="BGYRO",
                ifo=1,
                tin=1,
                tout=1,
                polar=0,
                ncols=None,
                GCj=gcj,
                GCi=gci,
                Real=real_vals
            )

    temp_bulk_path = output_file + ".tmp"
    model.write_bdf(temp_bulk_path, size=8, is_double=False)

    with open(temp_bulk_path, "r") as f:
        bulk_cards = [
            line for line in f
            if not line.strip().startswith("$pyNastran") and not line.strip().startswith("ENDDATA")
        ]

    if os.path.exists(temp_bulk_path):
        os.remove(temp_bulk_path)

    include_section = (
        "$\n"
        "$ Structural Model\n"
        f"INCLUDE '{struct_name}'\n"
        "$\n"
        "ENDDATA\n"
    )

    with open(output_file, "w") as f:
        f.writelines(pre_bulk_lines)
        f.writelines(bulk_cards)
        f.write(include_section)

    return output_file


def split_nastran_deck(
        input_bdf_path: str, 
        output_dir: str) -> list:
    """Splits a combined Nastran BDF into structural and aerodynamic models, discarding solution and executive control directives.
    Args:
        input_bdf_path (str): filepath of NASTRAN .bdf model from FEMAP file>export>analysis model

    Returns:
        list (str): [structural_model_bdf, aero_model_bdf]
    """
    # Aerodynamic card types (add keywords as needed)
    aero_cards = {
        "AERO",
        "AEROS",
        "CAERO1",
        "CAERO2",
        "CAERO3",
        "CAERO4",
        "CAERO5",
        "PAERO1",
        "PAERO2",
        "PAERO3",
        "PAERO4",
        "PAERO5",
        "SPLINE1",
        "SPLINE2",
        "SPLINE3",
        "SPLINE4",
        "SPLINE5",
        "AEFACT",
        "AESTAT",
        "AESURF",
        "MKAERO1",
        "MKAERO2",
        "FLUTTER",
        "FLFACT",
        "GUST",
        "SET1",
    }

    # Solution/control keywords to discard (Executive, Case Control, Solution Params)
    control_keywords = {
        "INIT",
        "NASTRAN",
        "ID",
        "SOL",
        "TIME",
        "GEOMCHECK",
        "CEND",
        "TITLE",
        "ECHO",
        "SPC",
        "METHOD",
        "FMETHOD",
        "AESYMXZ",
        "AESYMXY",
        "BEGIN",
        "PARAM",
        "ENDDATA",
        "DISPLACE",
        "SPCFORCE",
        "STRESS",
        "STRESS(PLOT"
    }

    with open(input_bdf_path, "r", encoding="utf-8", errors="ignore") as f:
        raw_lines = f.readlines()

    # 1. Group multi-line continuation entries into complete logical cards
    cards = []
    current_card = []

    for line in raw_lines:
        line_clean = line.rstrip("\r\n")

        # Comment line: attach to current block or preserve as single-line card
        if line_clean.strip().startswith("$"):
            if current_card:
                cards.append(current_card)
                current_card = []
            cards.append([line_clean])
            continue

        # Blank line
        if not line_clean.strip():
            if current_card:
                cards.append(current_card)
                current_card = []
            continue

        # Continuation line (+ or *)
        if line_clean.startswith("+") or line_clean.startswith("*"):
            current_card.append(line_clean)
        else:
            # Start of a new card
            if current_card:
                cards.append(current_card)
            current_card = [line_clean]

    if current_card:
        cards.append(current_card)

    # 2. Categorize cards
    struc_deck = []
    aero_deck = []
    pending_comments = []

    for card in cards:
        first_line = card[0].strip()

        # Buffer comments so they stay attached to the card beneath them
        if first_line.startswith("$"):
            pending_comments.append(card[0])
            continue

        # Determine card keyword (handles comma-free or column fixed-field format)
        if "," in first_line:
            keyword = first_line.split(",")[0].strip().upper()
        else:
            keyword = first_line[:8].strip().upper()

        if len(keyword.split(" ")) > 1:
            keyword = keyword.split(" ")[0]

        # Ignore Executive / Case Control / PARAM cards
        #if keyword in control_keywords:
        #if any(key in keyword for key in control_keywords):
        if keyword in control_keywords:
            pending_comments = []  # Discard associated comments
            continue

        # Route to Aero or Structural
        if keyword in aero_cards:
        #if any(key in keyword for key in aero_cards):
            if pending_comments:
                aero_deck.extend(pending_comments)
                pending_comments = []
            aero_deck.extend(card)
        else:
            if pending_comments:
                struc_deck.extend(pending_comments)
                pending_comments = []
            struc_deck.extend(card)

    #filter out AERO command land that may have ended up in aero deck
    aero_deck = [line for line in aero_deck if not "AERO " in line]

    #make file names 
    base_file_name = input_bdf_path.split(".")[0]
    output_struc_path = output_dir + "/" + base_file_name + "_STRUCT.bdf"
    output_aero_path = output_dir + "/" + base_file_name + "_AERO.bdf"

    # 3. Write out both bdf files
    with open(output_struc_path, "w", encoding="utf-8") as f_struc:
        f_struc.write("$ ===================================================\n")
        f_struc.write("$ STRUCTURAL MODEL DECK\n")
        f_struc.write("$ ===================================================\n")
        f_struc.write("\n".join(struc_deck) + "\n")

    with open(output_aero_path, "w", encoding="utf-8") as f_aero:
        f_aero.write("$ ===================================================\n")
        f_aero.write("$ AERODYNAMIC MODEL DECK\n")
        f_aero.write("$ ===================================================\n")
        f_aero.write("\n".join(aero_deck) + "\n")

    print(
        f"Separation complete:\n  - Structural: {output_struc_path}\n  - Aero: {output_aero_path}"
    )

    return output_struc_path, output_aero_path


def add_whirl_flutter_dmig_to_bdf(
    xRUN_bdf_filepath: str,
    hub_grid_id: int,
    mach_matrices: dict,
    num_complex_roots: int = 30
):
    """
    Applies whirl flutter DMIG matrices using PyNastran as a strict formatter, 
    but safely appends the cards as raw text to preserve INCLUDE statements.
    """
    if not isinstance(hub_grid_id, int):
        raise ValueError("hub_grid_id must be an integer")

    # 1. Spin up a blank pyNastran model just to handle the strict formatting
    temp_model = BDF()

    # 2. Build all DMIG cards in the temporary model
    for mach in sorted(mach_matrices.keys()):
        gyro_dict, damping_dict, stiffness_dict = mach_matrices[mach]
        m_id = int(round(float(mach) * 100))
        
        k_name = f"KPROP{m_id}"
        b_name = f"BPROP{m_id}"

        # Format Stiffness Matrix (KPROP)
        k_gcj, k_gci, k_real = [], [], []
        for (r, c), val in stiffness_dict.items():
            if abs(val) > 1e-12:
                k_gcj.append((hub_grid_id, int(c)))
                k_gci.append((hub_grid_id, int(r)))
                k_real.append(-float(val)) # Nastran LHS sign flip

        if k_real:
            temp_model.add_dmig(
                name=k_name,
                ifo=1, tin=1, tout=1, polar=0, ncols=None,
                GCj=k_gcj, GCi=k_gci, Real=k_real
            )

        # Format Damping Matrix (BPROP = Gyro - Aero Damping)
        b_gcj, b_gci, b_real = [], [], []
        all_b_keys = set(gyro_dict.keys()).union(set(damping_dict.keys()))
        for (r, c) in all_b_keys:
            val = float(gyro_dict.get((r, c), 0.0)) - float(damping_dict.get((r, c), 0.0))
            if abs(val) > 1e-12:
                b_gcj.append((hub_grid_id, int(c)))
                b_gci.append((hub_grid_id, int(r)))
                b_real.append(val)

        if b_real:
            temp_model.add_dmig(
                name=b_name,
                ifo=1, tin=1, tout=1, polar=0, ncols=None,
                GCj=b_gcj, GCi=b_gci, Real=b_real
            )

    # 3. Add the EIGC card for Complex Eigenvalue Extraction (Method 20)
    temp_model.add_eigc(
        sid=20, 
        method='HESS', 
        neigenvalues=num_complex_roots,
        norm='MAX', 
        grid=None, 
        component=None, 
        epsilon=None
    )

    # 4. Extract the strictly formatted lines directly from the PyNastran objects
    # This bypasses the need for model.write_bdf() and its INCLUDE resolution
    dmig_cards = []
    
    # Grab EIGC lines
    for eid, eigc in temp_model.methods.items():
        dmig_cards.append(eigc.write_card(size=8, is_double=False))
        
    # Grab DMIG lines
    for name, dmig in temp_model.dmigs.items():
        dmig_cards.append(dmig.write_card(size=8, is_double=False))

    dmig_cards.append("$DYNAMIC\n")
    
    # 5. Inject into the original master deck text file
    file_dir, file_name = os.path.split(xRUN_bdf_filepath)
    name, ext = os.path.splitext(file_name)
    output_bdf_path = os.path.join(file_dir, f"{name}_WHIRL{ext}")

    with open(xRUN_bdf_filepath, "r") as fin, open(output_bdf_path, "w") as fout:
        case_control = True
        for line in fin:
            if line.strip() == "BEGIN BULK":
                case_control = False

            if line.strip() == "ENDDATA":
                fout.writelines(dmig_cards)
                fout.write(line)
                continue

            if case_control:
                if line.strip().startswith("METHOD"):
                    fout.write(line)
                    fout.write("    CMETHOD = 20\n")
                    continue

                if line.strip().startswith("FMETHOD"):
                    fout.write(line)
                    parts = line.split("=")
                    if len(parts) == 2:
                        try:
                            fmethod_id = int(parts[1].strip())
                            if fmethod_id > 1000:
                                m_id = fmethod_id - 1000
                                fout.write(f"    K2PP = KPROP{m_id}\n")
                                fout.write(f"    B2PP = BPROP{m_id}\n")
                        except ValueError:
                            pass
                    continue
            fout.write(line)

    return output_bdf_path


def update_struct_bdf_hub_grid(
    struct_bdf_filepath: str, 
    hub_grid_id: int, 
    x_vector: list, 
    z_vector: list
) -> str:
    """
    Directly modifies a Nastran structural BDF text file to create a custom local 
    coordinate system and assigns it to the CD field of a specific GRID card.
    """
    hub_found = False
    origin = np.zeros(3)
    max_cid = 0
    lines = []
    
    with open(struct_bdf_filepath, 'r') as f:
        lines = f.readlines()
        
    for line in lines:
        if line.startswith('CORD2') or line.startswith('CORD1'):
            try:
                cid = int(line[8:16].strip())
                if cid > max_cid:
                    max_cid = cid
            except ValueError:
                pass
                
        # Look for the target GRID card
        if line.startswith('GRID    ') or line.startswith('GRID,'):
            if ',' not in line:
                gid_str = line[8:16].strip()
                if gid_str and int(gid_str) == hub_grid_id:
                    hub_found = True
                    x_str = line[24:32].strip()
                    y_str = line[32:40].strip()
                    z_str = line[40:48].strip()
                    
                    def parse_nastran_float(s):
                        if '-' in s[1:]: s = s[0] + s[1:].replace('-', 'E-')
                        if '+' in s[1:]: s = s[0] + s[1:].replace('+', 'E+')
                        return float(s)
                        
                    origin[0] = parse_nastran_float(x_str)
                    origin[1] = parse_nastran_float(y_str)
                    origin[2] = parse_nastran_float(z_str)

    if not hub_found:
        raise ValueError(f"GRID {hub_grid_id} not found in {struct_bdf_filepath}.")

    # Calculate the new CORD2R geometry
    new_cid = max_cid + 1
    z_point = origin + np.array(z_vector)
    x_point = origin + np.array(x_vector)

    # FIXED CORD2R FORMAT: Ensure z_point[2] (B3) is safely on the first line
    cord2r_lines = [
        "$ Propeller Hub Local Coordinate System (DMIG Alignment)\n",
        f"{'CORD2R':<8}{new_cid:>8d}{0:>8d}{origin[0]:>8.2f}{origin[1]:>8.2f}{origin[2]:>8.2f}{z_point[0]:>8.2f}{z_point[1]:>8.2f}{z_point[2]:>8.2f}+CRD{new_cid:03d}\n",
        f"+CRD{new_cid:03d}{x_point[0]:>8.2f}{x_point[1]:>8.2f}{x_point[2]:>8.2f}\n"
    ]

    # Write the modified file back out
    with open(struct_bdf_filepath, 'w') as f:
        injected_cord = False
        for line in lines:
            if not injected_cord and not line.startswith('$'):
                f.writelines(cord2r_lines)
                injected_cord = True
                
            # Overwrite Field 7 (CD) on the specific hub GRID
            if line.startswith('GRID    ') and int(line[8:16].strip()) == hub_grid_id:
                prefix = line[:48]
                suffix = line[56:] if len(line) > 56 else "\n"
                f.write(f"{prefix}{new_cid:>8d}{suffix}")
            else:
                f.write(line)
                
    return struct_bdf_filepath