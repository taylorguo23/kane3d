import numpy as np, matplotlib as mpl, matplotlib.pyplot as plt, json, textwrap
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextToPath
from matplotlib.patches import Rectangle
from pathlib import Path
mpl.rcParams.update({'pdf.fonttype':42,'font.size':9,'font.family':'DejaVu Sans','mathtext.fontset':'dejavusans','axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#8DA4A7','xtick.color':'#435969','ytick.color':'#435969'})
navy='#102D43';body='#19394C';green='#006D67';rust='#B53F23';blue='#325CA4';muted='#506875';pale='#EAF4F4'
pdf=PdfPages('Kane3D-Carbon-response.pdf');pg=0
masks=np.load('masks.npz')
def text(x,y,s,size=10,c=body,bold=False,**kw):
    f.text(x/612,1-y/792,s,fontsize=size,va='top',color=c,weight='bold' if bold else 'normal',**kw)
def box(x,y,w,h,c):
    f.add_artist(Rectangle((x/612,1-(y+h)/792),w/612,h/792,transform=f.transFigure,fc=c,ec='none',zorder=-2))
def wrap(s,w,z):
    p=FontProperties(size=z); t=TextToPath()
    out=['']
    for word in s.split():
        if t.get_text_width_height_descent((out[-1]+' '+word).strip(),p,False)[0]>w:out.append(word)
        else:out[-1]=(out[-1]+' '+word).strip()
    return out
def para(y,s,size=10.1,x=47,w=518,c=body):
    lines=wrap(s,w,size)
    for j,line in enumerate(lines):text(x,y+j*size*1.39,line,size,c)
    return y+size*1.39*len(lines)
def section(y,title,s):
    text(47,y,title,11,green,True)
    return para(y+19,s)+13
def begin(tag,title,lead):
    global pg,f
    pg+=1;f=plt.figure(figsize=(8.5,11))
    text(47,32,'KANE3D    /    METHODS REVIEW',9,green,True)
    text(565,32,'14 DEC 2026     •     RESPONSE TO CARBON',8,muted,True,ha='right')
    box(47,52,518,1,navy);text(47,69,tag,9,rust,True)
    text(47,88,title,18,navy,True)
    return para(122,lead,10.8,c=muted)+13
def end(y,source):
    print('Page',pg,'bottom',int(y))
    box(47,743,518,.65,'#B7CBCC')
    text(47,753,source,7.6,muted)
    text(565,753,'%02d'%pg,8,green,True,ha='right')
    pdf.savefig(f);plt.close(f)
def table(y,headers,rows,xx,step=24):
    for j,r in enumerate([headers]+rows):
        if j%2==0:box(47,y-5,518,step,navy if j==0 else pale)
        for x,v in zip(xx,r):text(x,y,str(v),9,'white' if j==0 else body,j==0)
        y+=step
    return y+12
def math(y,s,z=13):
    box(47,y,518,41,pale);text(306,y+10,s,z,navy,ha='center')
    return y+54
def axis(x,y,w,h):
    ax=f.add_axes([x/612,1-(y+h)/792,w/612,h/792]);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);return ax
def atoms(name,x,y,w,title):
    a=axis(x,y,w,w);L=masks[name+'_L'];pos=masks[name+'_xyz'];bb=masks[name+'_cut'];species=masks[name+'_species']
    a.set_aspect('equal');a.axis('off')
    for i in [0,1]:
        for j in [0,1]:
            v=pos[:,:2]+[L[0]*i,L[1]*j]
            a.scatter(*v.T,s=5 if 'Hg' in name else 11,c=np.where(species==0,blue,green),alpha=.55,lw=0)
            if len(bb):a.scatter(*v[bb].T,s=6 if 'Hg' in name else 14,color=rust,lw=0)
    a.axhline(L[1],c=muted,ls=':',lw=.65);a.axvline(L[0],c=muted,ls=':',lw=.65)
    a.set(xlim=(-.09,2*L[0]+.09),ylim=(-.09,2*L[1]+.09))
    text(x+w/2,y-16,title,9,navy,True,ha='center')
y=begin('01    /    DECISION','Make the neck the unit of verification','Carbon, I support the release hold, the separate handling of unpublished data and the two review checkpoints. I would make one change to the design. Require proof that the simulated crystal connects across the intended directions before interpreting its bands.')
y=table(y+5,['Finding','New evidence from CPU calculations','Decision'],[
['Geometry change','8 of 8 archived counts match the cylinder mode','Version the geometry'],
['HgTe, 5.4 nm','Same 2,425 atoms at four neck settings','Retire this default sweep'],
['PbSe, 20 orbitals/site','Flat level becomes dispersive by 96.0 meV¹','Keep as a control'],
['Boundary calculation','3,940 orbitals reduce to 720 at fixed energy','Develop as a second path'],
['Release posture','No fresh GPU campaign or matched experiment','Keep v2.3 on hold']],[54,185,425],25)
y=section(y,'What is worth publishing','The core contribution is a way to carry a specific nanocrystal geometry from the atomic mask to a measurable local spectrum. The GPU implementation reuses orbital blocks and omits empty volumes. The new CPU prototype checks periodic connectivity, then eliminates the dot interior exactly at a fixed complex energy. Together these address two different costs, large disordered arrays and repeated wavevectors of periodic cells.')
y=section(y,'What changed from the earlier recommendation','Move deterministic checks into every affected build. Reserve independent model review for the registered design and the final release candidate. The old mixed evidence archive stays outside the publication tree. Rebuild public tests from approved sources. Prose corrections alone cannot repair an operator or restore a missing bond.')
y=section(y,'Recommended paper structure','Lead with the atomistic representation and a falsifiable neck experiment. Follow with the operator checks, the periodic reduction and the large-array memory ledger. Separate conditional device or collective-emission examples until they inherit physical parameters from verified calculations.')
y=para(y+1,'¹ Difference between the highest and lowest sampled conduction-edge energies at Γ, X and M in a small square model. No full-zone bandwidth, measured mobility or device prediction is inferred.',9,c=muted)
end(y,'Review basis    Carbon response dated 14 December 2026  •  v2.2.1 source  •  fresh CPU controls')
y=begin('02    /    REPRODUCIBILITY','The same inputs now build a different solid','The benchmark omits the neck mode. I rebuilt the eight configurations under both geometry rules in v2.2.1. The older cylinder reproduces all eight archived counts. The contact default reproduces only the isolated reference.')
rows=[];migr=json.load(open('migration.json'))
for label,r in zip(['HgTe SC  0.0 nm','HgTe SC  1.5 nm','HgTe SC  2.5 nm','HgTe SC  3.5 nm','PbSe square  7','PbSe square  8','PbSe honeycomb','HgTe honeycomb'],migr):
    rows.append([label,f"{r['archive_atoms']:,}",f"{r['legacy_cylinder']['atoms']:,}",f"{r['epitaxial_contact']['atoms']:,}",'/'.join(map(str,r['epitaxial_contact']['ranks'])),f"{r['archive_width_meV']:.2f}"])
y=table(y+3,['Cell / neck','Archive','Cylinder','Contact','Rank¹','Old W (meV)'],rows,[54,191,266,348,425,481],22)
y=para(y,'¹ Periodic connectivity rank per connected component under the contact default. Two zeros denote two isolated components. W is the archived sampled electron width, never a new result for the contact masks.',8.9,c=muted)+15
y=section(y,'How to interpret the discrepancy','For the HgTe simple-cubic sweep, the 12-cell pitch is 7.754 nm. The 5.4 nm core leaves 2.354 nm between opposing faces. The default contact rule leaves the same atom mask at every neck request. All four masks have the same byte digest. The cylinder construction can span this gap, but representing a long bridge changes the physical model.')
y=section(y,'A count match is evidence of a version change','I would preserve the legacy branch for historical reproduction. Equal counts do not uniquely determine atom positions or hoppings. Regenerate the old plots only with a declared geometry, material card, passivation and mesh. Archive the mask, the periodic edge list and a small operator regression at a generic wavevector.')
y=section(y,'One more correction to the audit','The benchmark source warms up and takes medians over three dense and five block-sparse steps on GPU. The archived end-to-end run still lacks between-run spread. State the distinction and repeat like-for-like timings, including the same strain and precision.')
end(y,'migration.py  •  track_a3_multimaterial_qd_and_chebfd.json  •  bench_kane3d_v2_1_gpu.py, lines 629–677 and 1786–1890')
y=begin('03    /    ATOMISTIC STRUCTURE','Count paths through the periodic cell','Use the connected components of the actual hopping graph. Each directed bond i → j carries an integer translation tᵢⱼ that identifies the cell containing its endpoint. A bond crossing a drawn box boundary is insufficient on its own.')
y=math(y,r'$p_j=p_i+t_{ij}\quad\mathrm{on\ a\ tree},\qquad w_{ij}=p_i+t_{ij}-p_j,\qquad d=\mathrm{rank}\{w_{ij}\}$',12)
y=para(y,'The residual vector w records how far a closed path translates the crystal. A rank of zero means isolated copies. Ranks one, two and three allow a chain, sheet or network. For a slab require paths along both in-plane axes and no path through the vacuum. This is a necessary test for transport. Disorder can still localize the states. [1]')+22
atoms('Hg12_2.5',72,y,164,'12 cells  •  2.5 nm request')
atoms('Hg9_2.5',355,y,164,'9 cells  •  2.5 nm request')
y+=173
y=para(y,'Atomic projections over two repeats per direction. Teal and blue show the two sublattices. Orange marks endpoints of cell-crossing bonds, including those normal to the page. The panels have different pitches.',8.8,c=muted)+13
y=section(y,'A 3D control that actually connects','At 9 cells the HgTe pitch is 5.815 nm. Requests of 0, 1.5, 2.5 and 3.5 nm produce 2,484, 2,559, 2,799 and 3,459 atoms. Their ranks are 0, 3, 3 and 3. At 8 cells even the zero-neck mask already spans all three directions. The 9-cell family is a useful control for connectivity. Its smaller pitch requires separate physical justification.')
y=section(y,'Generalize with care','The prototype reconstructs first-neighbor bonds from the two selected crystal lattices. Production should use every nonzero hopping block, including longer-range and ligand links. Test graph rank, intended and unintended neighbors, facet normals, atomic cross-section and periodic multiplicity together.')
end(y,'geometry.py and network.json  •  HgTe lattice constant 6.4615 Å  •  truncated cubes  •  one dot per simple-cubic cell')
y=begin('04    /    BLOCH PHASES','A changing matrix can still have flat bands','Add a gauge test to Carbon’s parameter-sensitivity check. A change of orbital phases can change the matrix while preserving every eigenvalue. Test the spectrum or remove those phases explicitly.')
y=math(y,r'$H_{ij}(k)=T_{ij}\,e^{2\pi i k\cdot t_{ij}},\qquad d=0\ \Longrightarrow\ H(k)=U(k)^\dagger H(0) U(k)$')
y=para(y,'In the cell-boundary convention, zero winding makes every translation a difference of vertex offsets. Taking Uᵢᵢ = exp(2πi k·pᵢ) removes the Bloch phase. The code also includes the primitive-cell origin in U to match the stencil gauge. Thus a genuine isolated component cannot acquire a miniband from a boundary phase alone.')+16
y=table(y,['PbSe mask','Rank','Raw change, x','After gauge, x','After gauge, z'],[
['Honeycomb 12 × 12 × 6','0 / 0','1.56%','1.98 × 10⁻¹⁶','2.03 × 10⁻¹⁶'],
['Honeycomb 24 × 42 × 6','2','0.78%','0.179','2.04 × 10⁻¹⁶'],
['Square 7 × 7 × 7','0','2.64%','2.02 × 10⁻¹⁶','1.99 × 10⁻¹⁶'],
['Square 6 × 6 × 6, fused','2','3.09%','0.0465','2.08 × 10⁻¹⁶']],[53,232,288,388,480],23)
y=para(y,'Relative vector residuals against H(k)x for one fixed complex probe. The x and z twists are 0.173 and 0.413 in fractional coordinates. A nonzero residual for this gauge alone cannot prove a dispersive band.',8.9,c=muted)+16
y=section(y,'Build a commensurate honeycomb before assigning K','The four-dot rectangular tile requires a y/x ratio near √3. The grid also requires n_z to divide both in-plane counts. A 24 × 42 × 6 box with 3 × 3 tiles gives 36 dots, 54 nominal bridges, 20,538 active atoms and one rank-two component. Its vertical and diagonal neighbor distances are about 2.847 and 2.825 nm.')
y=section(y,'Connectivity is only the first constraint','The tiled control checks connectivity. It does not reproduce a specific crystalline honeycomb. Kalesaki et al. orient the plane normal along ⟨111⟩ and distinguish {110} and {111} attachment. Build that orientation, test buckling and sublattice symmetry, then fold the primitive K point into the chosen supercell. [2]')
end(y,'gauge.py  •  gauge.json  •  qd_geometries.py, lines 112–120 and 2104–2128  •  axes tested independently')
y=begin('05    /    CONTROLLED ATOMISTIC CALCULATION','A neck turns a flat level into a band','I ran the 20-orbital PbSe model with spin–orbit coupling at fixed pitch, core size and material card. Changing only the requested neck from 0 to 1.0 nm adds 18 atoms and opens periodic paths in x and y.')
a=axis(102,y+18,438,146)
s=json.load(open('occupancy.json'))
for r,co,title,mark in [(s[:3],blue,'Isolated, 179 atoms','s'),(s[3:],rust,'Connected, 197 atoms','o')]:
    a.plot(range(3),[x['LUMO_eV'] for x in r],marker=mark,color=co,label=title,lw=1.7,ms=5)
a.set(xticks=[0,1,2],xticklabels=['Γ (0, 0)','X (½, 0)','M (½, ½)'],ylabel='Conduction edge (eV)',ylim=(.807,.937))
a.legend(loc='lower right',frameon=False,fontsize=8)
y+=197
y=table(y,['PbSe cell','Γ (eV)','X (eV)','M (eV)','Sampled span'],[
['Isolated conduction edge','0.906896','0.906896','0.906896','< 10⁻⁹ meV'],
['Fused conduction edge','0.825334','0.872013','0.92.349','96.02 meV'],
['Fused valence edge','−0.424750','−0.467988','−0.538102','113.35 meV']],[54,248,326,402,475],23)
y=section(y,'Three numerical checks on the same model','I assembled a sparse matrix from Cartesian neighbor pairs, sharing the local orbital tables with the stencil. The largest relative action error was 1.50 × 10⁻¹⁶ across eight probes. The largest recurrence error through degree 32 was 5.66 × 10⁻¹⁶. Shift-invert ARPACK levels matched the occupied and empty edges from dense Hermitian diagonalization within 1.59 × 10⁻¹³ eV.')
y=section(y,'What this controls','The slab uses a 4 × 4 × 4 repeat, 0.61 nm lattice parameter, 1.9 nm truncated cubes, 2.44 nm pitch and zero added surface shifts. Ionic occupation is 8 per anion and 2 per cation, yielding 910 and 994 occupied spin-orbitals. Both models use the same convention. The line segments guide the eye. The three samples cannot locate all extrema or establish experimental accuracy.')
end(y,'spectrum.py  •  occupancy.py  •  complex128 CPU  •  12 shift-invert eigenpairs near 0.1 eV  •  no fit to experiment')
y=begin('06    /    NEW PROTOTYPE','Reuse the interior at every wavevector','A CQD array often has many atoms inside each dot and few bonds crossing a cell face. Put the Bloch phase on those bonds. Collect their endpoint orbitals into B and all remaining orbitals into I. At fixed complex energy z, only the boundary block changes with k.')
y=math(y,r'$S_B(z,k)=z I_B-H_{BB}(k)-H_{BI}(z I_I-H_{II})^{-1}H_{IB}$',13.5)
y=para(y,'For a boundary source b, solve Sᴮ xᴮ = b and reconstruct the interior with xᴵ = (zI − Hᴵᴵ)⁻¹ Hᴵᴮ xᴮ. The projected Green function is Sᴮ⁻¹. The interior term can be computed once per energy, then reused for the entire k path. This identity is exact for the declared partition. A new energy or geometry requires fresh work.')+10
a=axis(111,y+14,433,127);runs=json.load(open('reduction.json'))
for E,co in [(.825,green),(.9,blue)]:
    sub=[r for r in runs if r['E_eV']==E]
    a.plot([r['index'] for r in sub],[r['LDOS_per_contact_orbital_eV_inv'] for r in sub],'.-',lw=1.4,ms=4,color=co,label=f'{E:.3f} eV')
a.set(xticks=[0,10,20,30],xticklabels=['Γ','X','M','Γ'],ylabel='Boundary LDOS\nper orbital (eV⁻¹)',xlim=(0,30))
a.legend(frameon=False,ncol=2,fontsize=8,loc='upper center')
y+=169
y=section(y,'What ran','For the fused PbSe control, 18 bonds cross the x or y boundary. Their 36 endpoint atoms carry 720 orbitals. Eliminating 3,220 interior orbitals reduces the repeated system from 3,940 to 720 unknowns. I evaluated 31 path samples including the closing Γ at two energies with 20 meV imaginary broadening. Each curve is −Im Tr(Sᴮ⁻¹)/(π × 720).')
y=section(y,'Verification and cost','For one fixed complex boundary source, the largest full-stencil residual over 62 solves was 1.30 × 10⁻¹⁴ or less. Eight direct dense comparisons had relative errors below 9.6 × 10⁻¹⁵. The repeated dimension falls by 5.47×. The prototype still stores dense interior factors and builds full matrices for verification. Time the setup, reuse, memory and break-even point before claiming acceleration.')
end(y,'reduction.py and reduction.json  •  newly tested CPU prototype, separate from the released source  •  prior work [3]')
y=begin('07    /    LARGE DISORDERED ARRAYS','Spend memory on wavefunctions','The existing solver takes a complementary approach. For a large irregular array, apply the atomistic Hamiltonian directly from a lattice mask and reusable orbital blocks. Avoid a dense boundary inverse when the system has no small repeated interface.')
y=math(y,r'$(H x)_i=D_i x_i+\sum_{j\in\mathcal{N}(i)} T_{ij}\,e^{i k\cdot R_{ij}}x_j,\qquad v_{m+1}=2\widetilde{H}v_m-v_{m-1}$',12.5)
y=para(y,'D includes on-site energies and spin–orbit coupling. T carries species, bond direction and any applied strain. A packed mask selects active neighbors. With the spectrum scaled inside [−1,1], vₘ = Tₘ(H̃)r is a Chebyshev vector. Product identities recover two scalar moments per step from inner products [4].')+9
y=math(y,r'$\mu_{2m}=2\Vert v_m\Vert^2-\mu_0,\qquad \mu_{2m+1}=2\,\mathrm{Re}\langle v_{m+1},v_m\rangle-\mu_1$',12)
y=table(y,['Archived A100 case','Physical atoms','Allocated sites','Recorded peak'],[
['Full 256³ conventional cells','134,217,728','134,217,728','20.602 GiB'],
['Porous 320³ box, 8,000 dots','40,058,787','97,176,704','15.309 GiB']],[54,262,371,477],25)
y=section(y,'Which number matters','The 320³ box contains 262,144,000 possible sites. Occupied 4³ primitive-cell blocks retain 37.07% of them, including padding. At ten complex64 amplitudes per site, two full vectors alone need 39.06 GiB. The compact vectors need 14.48 GiB before masks and other storage. The recorded 15.309 GiB is an archived KPM peak with 2,048 moments and one random vector. It demonstrates capacity, not gap convergence.')
y=section(y,'Use a transparent baseline','At 1,342,177,280 rows and 19.8 nonzeros per row, modeled complex64 CSR with 32-bit columns and 64-bit row offsets costs 307 GiB. The nonzero count exceeds a signed 32-bit offset. Dividing by a 32 MiB mask gives 9,824× for storage of the operator representation only. Neither that ratio nor the modeled 15.87× working-set comparison is a measured speedup. KITE already supports extremely large real-space calculations. [5]')
end(y,'v2.1 Track A1 JSON, SHA-256 9ab36b45bccf…  •  kpm_and_chefsi.py  •  block_sparse_stencil.py  •  archive only')
y=begin('08    /    FINAL STRUCTURE DESIGN','One physical specification, two solver paths','Make geometry, material and boundary conditions a shared input to both methods. A computed observable must remain traceable to the same physical specification across all representations.')
y=section(y,'1    Represent the realized crystal','Store the target and realized pitch, core and shell dimensions, facet orientation, atomic species, passivation and strain. Make neck mode explicit. For each intended contact store the crossing bonds, narrowest atomic section and neighbor identity. Fail an intended network if it disconnects. An intentionally isolated reference should pass with rank zero.')
y=section(y,'2    Generate the Hamiltonian and its observables together','Use one definition of each directed hopping block, its Hermitian reverse and its phase derivative. Record the basis and material card on every figure. Under a passive rotation check covariance with both orbital and spin factors. Physical misalignment must change the bond geometry. For degenerate spinors compare subspace projectors or summed transition strengths instead of individual SVD vectors.')
y=section(y,'3    Route by observable','Use the matrix-free recurrence for large disordered DOS, local DOS and response. Use boundary elimination for periodic, narrow-contact cells at a limited number of energies. The existing FFT virtual-crystal preconditioner eliminates anion or cation variables in a reference crystal. The new reduction eliminates the actual interior of a finite cell. Keep these two uses of the Schur complement distinct.')
y=section(y,'4    Preserve a controlled route to reduced models','Derive reduced hoppings, dipoles and currents from the atomistic eigenspaces or Green function. Save their sources, training region and errors on unseen sizes, orientations and necks. Keep effective models as a separate class if this link is missing. A toy analytic limit can be a good test without becoming a physical prediction.')
y=section(y,'5    Order the paper around evidence','Open with the neck-on and neck-off calculation. Present the graph proof, stencil and contact reduction. Next show solver parity and memory accounting, then the published experimental comparison. Keep the gate-dependent HgTe, PbS transport and collective-emission extensions secondary until each has a verified parameter chain and the correct observable.')
end(y,'Design recommendation  •  the new scripts are standalone controls  •  no production branch or manuscript changed')
y=begin('09    /    RESPONSE TO THE VERIFICATION CONTRACT','Keep two checkpoints and six local checks','I accept Carbon’s cadence. My earlier seven steps describe responsibilities that can be automated or grouped. They do not require seven separate model calls. These revisions make the local checks sensitive to physical failure.')
for h,s in [
('G1    Build public artifacts from an allowlist','Keep the internal estimator outside the public tree. Rebuild fixtures in a clean staging directory from licensed published or synthetic inputs. Inspect the assembled archive, notebooks, image labels and PDF. Removing a path from the current tree does not clear earlier revisions. Assess history separately before publication.'),
('G2    Test execution and sensitivity','Record the executed solver, material card, mask and configuration at runtime. Perturb one relevant parameter and check the predicted invariant or response. A static call edge or a field read can pass with no physical effect. Require applicable fields only.'),
('G3    Attribute hardware per operation','Record synchronized timings, named computation, CPU fallback, transfers, peak memory, precision and physical orbital count. Run paired warm comparisons with the same input, including at least five measured repeats and spread. Label a memory-guard skip explicitly.'),
('G4    Include failures that a plausible result could hide','Replay the disconnected defaults and require the intended-network claim to fail. Also verify a connected control and a deliberately isolated dot. Test full versus reduced k grids and the ensemble distribution. Register statistical precision in advance. Thirty-two seeds alone do not certify convergence.'),
('G5    Bind meaning as well as the number','Include observable, units, normalization, material, geometry, code and input hashes, source location, comparator and applicability. An altered statement about causation or agreement requires a fresh decision even if its printed number stays fixed. Keep unknown evidence out of release claims.'),
('G6    Compare the rendered figure with the source','Resolve citations against publisher metadata and inspect the original panel, axes, caption and conditions. Combine the two audits by DOI, not list length. Require the plot script, data and rendered output to match. Reject a correct number attached to the wrong system.')]:
    y=section(y,h,s)
end(y,'Checkpoint A    preregister before GPU work     /     Checkpoint B    independent review of the exact candidate')
y=begin('10    /    EXTERNAL TESTS AND POSITIONING','The decisive experiment is spatially resolved','Predict where the electronic states live inside the crystal. A local measurement at the neck and at the dot center can discriminate models that give nearly the same global gap.')
y=section(y,'First validation target    PbSe neck and dot spectra','Kavrik et al. report mean dot and neck diameters of 5.7 ± 0.5 and 3.5 ± 0.6 nm from microscopy. They measure local tunneling gaps near 0.7 eV in dots and 1.1 eV at necks [6]. Reconstruct the distorted simple-cubic film and its exposed surface. Predict both spectra and their roughly +0.4 eV contrast under a single onset rule. Match the probe footprint, resolution and broadening. Reserve the spectra as holdouts.')
y=section(y,'Independent theory target    square PbSe','Kalesaki et al. use 4.28 and 4.89 nm nanocrystals at truncation q = 0.45 [7]. Reproduce their actual facet and size convention, band-edge locations and widths. The current inputs are 3.1 and 3.6 nm. Simply substituting the two larger diameters into the original thin boxes fails the vacuum check. Replicate in plane as needed to decouple pitch and slab height.')
y=section(y,'What the paper can say today','“We connect atomistic geometry to electronic dispersion by verifying the periodic connectivity of the realized hopping network. In a controlled PbSe slab, opening the neck produced a 96 meV spread in the sampled conduction edge. At fixed complex energy, exact elimination of the interior reduced the repeated linear system from 3,940 to 720 orbitals.” The 1.9 nm model is a numerical demonstration and the published film remains a future validation target.')
text(47,y,'Selected sources    /    click to open',10,green,True);y+=20
links=[
('1   Gao et al.   Dimensionality and multiplicity of crystal nets   (2020)','https://doi.org/10.1038/s41524-020-00409-0'),
('2   Kalesaki et al.   Honeycomb orientation and facets, Fig. 1   (2014)','https://doi.org/10.1103/PhysRevX.4.011010'),
('3   Mamaluy et al.   Contact block reduction for open nanostructures   (2005)','https://doi.org/10.1103/PhysRevB.71.245321'),
('4   Weiße et al.   The kernel polynomial method   (2006)','https://doi.org/10.1103/RevModPhys.78.275'),
('5   João et al.   KITE and large-scale real-space methods   (2020)','https://pmc.ncbi.nlm.nih.gov/articles/PMC7062052/'),
('6   Kavrik et al.   PbSe microscopy and tunneling spectroscopy, Figs. 1–2   (2022)','https://doi.org/10.1038/s41467-022-33955-w'),
('7   Kalesaki et al.   Square PbSe reference geometries and bands, Fig. 9   (2013)','https://doi.org/10.1103/PhysRevB.88.115431')]
for title,url in links:text(47,y,title,9.1,blue,url=url);y+=17
end(y,'No claim of first use of a Schur complement, periodic graph rank, KPM or matrix-free tight binding.')
y=begin('11    /    TECHNICAL REPLY TO CARBON','Resolve the remaining numerical disagreements','The two audits agree on the decision. Their reported percentages sometimes differ because the comparison order or reference denominator changed. The release record should preserve all four corners of each controlled comparison.')
y=table(y+4,['HgTe sheet ratio at 120 K','η = 16 meV','η = 38 meV','Broadening share¹'],[
['Ordered','10,212.23','971.92','62.4%'],
['Defect case²','2,819.15','235.83','65.8%']],[54,253,354,449],25)
y=para(y,'¹ Each row uses its own log-ratio drop divided by the total ordered-16 to defect-38 log drop. ² The 2,819.15 point comes from Carbon’s F3 report. This review has not independently rerun that point. The defect calculation changes multiple inputs.',9,c=muted)+15
y=section(y,'F3    Report both paths','The broadening effect depends on which structural case is held fixed. Giving the two orders equal weight attributes 64.1% of the log drop to broadening. This is a descriptive decomposition. It cannot identify a microscopic scattering mechanism. Calibrate gate capacitance and carrier density before converting a sheet slope into mobility.')
y=section(y,'F4    Identify the denominator and the fit window','For the same PbS seed, 357.63 is 29.7% above 275.77. Switching from the reduced grid to the full grid lowers the estimate by 22.9%. Both statements describe the same result. The acoustic-off estimates +0.2270 and +0.2378 meV/K remain unreconciled. Archive the temperature vector, fit mask, weights, card and code revision before selecting either value.')
y=section(y,'F5    Keep emission definitions separate','The 112.99 ps interval has no rising half-height crossing. The 193.17 ps peak-to-1/e time is an extraction from that trace. Specify excitation density, dephasing and filtering before comparing with experiment. A static mode ratio cannot supply an ensemble decay or absorption enhancement. Keep the PbS sum-rule test with its actual Hamiltonian.')
y=section(y,'F8–F12    Limit the claims to the evidence','Keep both HgTe basis sets visible. A poor 10-orbital energy fit limits predictions from that card without invalidating a kernel-capacity test. ARPACK and LAPACK test the solution of the same model. An external implementation with a separately constructed matched Hamiltonian remains an open benchmark.')
end(y,'Sources    Carbon technical review, F3–F5  •  previous simulation-only controls  •  no unpublished laboratory records')
pdf.close()
