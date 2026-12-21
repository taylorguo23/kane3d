import numpy as np, matplotlib as mpl, matplotlib.pyplot as plt, json, textwrap
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextToPath
from matplotlib.patches import Rectangle
from pathlib import Path
mpl.rcParams.update({'pdf.fonttype':42,'font.size':9,'font.family':'DejaVu Sans','mathtext.fontset':'dejavusans','axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#8DA4A7','xtick.color':'#435969','ytick.color':'#435969'})
navy='#102D43';body='#19394C';green='#006D67';rust='#B53F23';blue='#325CA4';muted='#506875';pale='#EAF4F4'
pdf=PdfPages('Kane3D-Gate0.pdf');pg=0
from gate0 import read,run
results=run()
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
    text(47,32,'KANE3D    /    EIGENVALUE METHODS',9,green,True)
    text(565,32,'14 DEC 2026     •     GATE 0     /     P13',8,muted,True,ha='right')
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
def annotate(y,s):
    return para(y,s,size=8.8,c=muted)+13
def atoms(w,x,y,width):
    t=np.load('sites'+str(w)+'.npz');X=t['X'];L=t['L'];b=t['b']
    ax=axis(x,y,width,width*.73)
    ax.set_aspect('equal');ax.axis('off')
    for m in range(2):
        for n in range(2):
            Y=X[:,:2]+L[:2]*[m,n]
            for (i,j),s in zip(t['p'],t['sh']):
                if not np.any(s):continue
                if not (0<=m+s[0]<2 and 0<=n+s[1]<2):continue
                ax.plot(*np.array([Y[i],Y[j]+L[:2]*s[:2]]).T,color=rust,lw=2,zorder=1)
            ax.scatter(*Y.T,s=9,color=blue,lw=0,alpha=.45)
            ax.scatter(*Y[b].T,s=17,color=rust,lw=0,zorder=5)
    ax.set(xlim=(-1,L[0]*2+1),ylim=(-1,L[1]*2+1))
    ax.axvline(L[0],color=muted,lw=.5,ls=':');ax.axhline(L[1],color=muted,lw=.5,ls=':')
    text(x+width/2,y-12,f'{w} nm request',9.4,navy,True,ha='center')
S=read('schur_trial');coup=read('coupling')
sweep=results['0.5']['block']+results['1.0']['block']
allruns=sweep+results['challenge']
Nsum=sum(r['roots'] for r in sweep)
mx=max(r['max_error'] for r in sweep)
res=max(r['residual'] for r in sweep)
y=begin('01    /    DECISION FOR CARBON','What can we leave out of a CQD calculation?','A dot confines electrons into shells. A neck allows those states to spread into neighboring dots. The question is how much of the interior response must be retained to predict a specified set of bands.')
y=section(y,'Set the target before choosing a solver','For this review the target is every state in (−0.60, 0.92) eV, counted with multiplicity, plus both occupied and unoccupied edges at each sampled wavevector. A standalone, energy-independent 16 × 16 Hermitian matrix has only 16 eigenvalues. It cannot return the full multiset of 3,940 eigenvalues.')
y=table(y+4,['Question','Answer from the controls'],[
['Can we just keep 16 states?','Worst edge error was 59.4 meV. The wider cell lost two levels at Γ.'],
['Does the omitted space matter?','At Γ one Schur expansion cut the worst error to 2.81 meV.'],
['Was one expansion sufficient?','No. The wavefunction residual reached 0.163 eV.'],
['Can we recover a whole window?',f'{Nsum} of {Nsum} levels matched across two cells and four wavevectors.'],
['Is a speed advantage established?','Open. Factorizations, reconstruction and checks still cost time.']], [54,230],25)
y=para(y,'For a two-level example, retain the dot level ε and eliminate a neck level η. The one equation E = ε + |t|²/(E − η) has two roots. A distant level shifts the dot energy by about |t|²/(ε − η). At resonance both states mix and split by 2|t|. Freezing the correction there would erase the mechanism.')+12
y=section(y,'What the project can defend now','The atoms that communicate across a periodic cell are a small subset of the dot. Their response changes with wavevector. The same interior calculation can be reused at each fixed energy. An independent count tells the solver how many roots to find.')
y=section(y,'What I would change in the manuscript','Keep the atoms fixed and vary how strongly electrons cross the neck. Show when the isolated-cell picture fails, then demonstrate how restoring the interior response repairs it. Place the failure and the corrected result in the same figure.')
y=section(y,'Scope of this decision','These are new CPU controls on small PbSe model cells built with Kane3D v2.2.1. They support a numerical method for selected states. Transfer to realistic arrays, experimental accuracy, speed and priority over existing methods remain open. Keep the publication hold while those claims are unresolved.')
end(y,'Internal technical addendum    •    independent review of the submitted code and new small-cell calculations')
y=begin('02    /    PHYSICAL PICTURE','What the neck changes','Two dots can exchange amplitude through the orbitals on the bonds that cross a cell face. An electron can enter a dot through one neck and return to a different neck after exploring the interior.')
atoms(.5,57,y+20,226);atoms(1.,321,y+20,226)
y+=198
y=annotate(y,'Top views of four periodic copies of the actual models. Rust marks endpoints and bonds crossing an internal cell boundary. Blue marks other projected sites. Several atoms overlap along the viewing direction.')
y=table(y+2,['Neck input','Atoms','Crossing bonds','Contact sites','Contact orbitals','All orbitals'],[
['0.5 nm','181','2','4','80','3,620'],['1.0 nm','197','18','36','720','3,940']],[54,136,203,308,395,501],22)
y=section(y,'Why a few states might work','For weak coupling, the lowest conduction and highest valence minibands can descend from a few confined levels. PbSe has four L valleys and spin. The rapidly varying Bloch phase can change the sign of a hopping amplitude as the number of atomic planes changes. A smooth envelope alone can miss which end of the band lies at Γ. [1, 2]')
y=section(y,'Why a few bonds do not guarantee a few states','A surface or neck resonance can lie almost exactly at the target energy. Even one bond can mix such a state strongly. Counting crossing atoms limits the size of the wavevector-dependent block. The strength of mixing depends separately on coupling and detuning.')
y=annotate(y,'One truncated cube per square cell, 1.9 nm nominal core, 2.44 nm pitch, 4 × 4 × 4 repeats, vacuum along z, first-neighbor PbSe card with spin, 20 orbitals per active atom, zero passivation shifts. Both hopping graphs span x and y only. Neck inputs specify the builder, not a measured diameter.')
end(y,'sites.py, cells.json and sites*.npz    •    Cartesian bond assembly checked against the CPU stencil')
y=begin('03    /    CONTROLLED PERTURBATION','Turn up the hopping without moving an atom','Use the wider cell at Γ. Cut just the bonds between periodic copies to obtain C. Restore those bonds with a common multiplier λ. This is a diagnostic of the model. It does not simulate a series of measured neck diameters.')
y=math(y,r'$H(\lambda)=C+\lambda T,\qquad T=H(1)-C,\qquad H_m=P_m^\dagger H(\lambda)P_m$')
y=para(y,'P₁₆ retains eight levels on either side of the filling in C. No parameters are fitted. For each full-space edge pair, the omitted probability is the mean squared norm outside P₁₆. This directly measures how much of the state the physical truncation discards.')+17
rows=[]
for d in coup:
    u=d['trial'][0]
    delta=np.abs(np.array(u['edges'])-d['edges'])*1000
    lost=np.array(u['lost_probability'])*100
    rows.append([f"{d['lam']:.1f}",f'{delta[0]:.3f}',f'{delta[1]:.3f}',f'{lost[0]:.3f}%',f'{lost[1]:.3f}%'])
y=table(y,['λ','Valence error','Conduction error','Valence loss','Conduction loss'],rows,[56,115,221,355,461],23)
y=annotate(y,'Energy errors are absolute, in meV. Loss is the probability outside the retained basis. At zero coupling the cut-cell basis reproduces its own edge states by construction.')
ax=axis(96,y+18,449,133)
for w,c in [(.5,blue),(1.,rust)]:
    regimes=results[str(w)]['static']
    ax.plot([r['m'] for r in regimes],[r['maximum_edge_meV'] for r in regimes],'-o',color=c,ms=4,lw=1.6,label=f'{w} nm request')
ax.set(xticks=[16,32,64,128,192,240],xlabel='Retained isolated-cell states',ylabel='Worst edge error (meV)',ylim=(-1,65))
ax.axhline(1,color=green,ls='--',lw=.9,label='1 meV target')
ax.legend(frameon=False,ncol=1,fontsize=8)
y+=198
y=section(y,'The useful limit is measurable','At one tenth of the full hopping, the two edge energies are within 0.2 meV. At full hopping neither cell meets a 1 meV worst-case target even at 240 states. The chart takes the maximum over both edges at four wavevectors for each cell. This rejects the tested bare projection. A fitted or energy-dependent model has a separate burden of proof.')
end(y,'coupling.py and projection.py    •    full-space dense eigenpairs for the hopping sweep    •    no learned weights')
y=begin('04    /    WHY A REDUCED OPERATOR CAN WORK','The omitted orbitals leave an energy dependence','Split a normalized eigenstate into retained amplitudes p and omitted amplitudes q. Write the blocks of the Hermitian matrix as A, V, V† and D. If E lies outside the spectrum of D, the second block equation can be solved exactly.')
y=math(y,r'$q=(E I-D)^{-1}V^\dagger p,\qquad [A+\Sigma(E)]p=Ep,\qquad\Sigma(E)=V(E I-D)^{-1}V^\dagger$',11.4)
y=para(y,'The electron may leave p, propagate through many omitted orbitals, and return. That entire excursion appears as the self-energy Σ. Its poles are why a small energy-dependent matrix can encode more roots than its dimension. States with no retained amplitude require separate accounting.')+14
y=math(y,r'$\delta=\mathrm{dist}(E,\mathrm{spec}\,D),\qquad \Vert q\Vert\leq \frac{\Vert V\Vert}{\delta}\Vert p\Vert,\quad \Vert\Sigma(E)\Vert\leq\frac{\Vert V\Vert^2}{\delta}$',12.2)
y=section(y,'A physical criterion for a trial basis','The ratio of coupling strength to energy separation bounds the discarded amplitude. These operator-norm bounds can be conservative. A small ratio is sufficient for small leakage. A large ratio calls for a direct check. A state count, the external shape or the neck width by itself supplies no such bound.')
y=section(y,'What the existing routine actually does','Linearize the self-energy around t. Write X = (tI − D)⁻¹V† and M = I + X†X. The derivative of Σ is negative semidefinite. In an orthonormal basis the first-order operator used by Kane3D is')
y=math(y,r'$H_{\rm eff}(t)=tI+M^{-1/2}[A+\Sigma(t)-tI]M^{-1/2}.$')
y=para(y,'If the band lies within h of t and the nearest omitted pole is distance d > h from t, a resolvent expansion bounds the neglected self-energy term by')+8
y=math(y,r'$\Vert \Sigma(E)-\Sigma(t)-(E-t)\Sigma^\prime(t)\Vert\leq\Vert V\Vert^2h^2/[d^2(d-h)].$',11.8)
y=annotate(y,'This bounds the operator remainder, not each final eigenvalue. A pole in the window invalidates this argument. Promote the resonant mode, narrow the interval or solve the energy-dependent problem directly. No value of d was assumed in the regressions.')
end(y,'Source    multiscale/wannier_patch.py, lines 648–763    •    elimination and Taylor remainder derived here')
y=begin('05    /    TEST OF THE EXISTING ROUTINE','The right answer at one edge can hide a failure','Use the full 3,940-orbital Γ cell as one cluster. Supply a time-reversal-paired version of the same 16-state subspace. Compare the unchanged Kane3D routine to a separate bordered solve. This test isolates a numerical kernel from the larger dimer assembly workflow.')
truth=np.array(sweep[4]['edges'])
rows=[]
for tag,uni in [('Bare, 16 states',read('projection1.0')[0]),('One anchor at 0.16 eV',S['center']),('First valence update',S['v'][0]),('First conduction update',S['c'][0])]:
    d=np.abs(np.array(uni['edges'])-truth)*1000
    rows.append([tag,f'{d[0]:.5f}',f'{d[1]:.5f}',str(uni['window_count'] if 'window_count' in uni else len(uni['window']))])
y=table(y+4,['Approximation','Valence error (meV)','Conduction error (meV)','Count / 12'],rows,[54,203,337,499],23)
y=annotate(y,'The reference edges are −0.424749652 and +0.825334238 eV. Select the nearest level on each side of 0.16 eV. The update uses the preceding computed edge, with no access to the dense answer. The far edge of a local update lies outside its intended scope.')
y=section(y,'What changes when the anchor moves','The first valence update reduces the valence error to 0.00014 meV. Reading the entire reduced spectrum at this same anchor would put the opposite edge about 141 meV away and count 14 states instead of 12. This is the clearest reason to define the target before scoring a model.')
y=para(y,'I reconstructed each full state by solving a constrained linear system for the response outside P. The plotted quantity below is the norm of Hψ − Eψ in the original basis. Each new anchor follows only its assigned edge.')+14
ax=axis(101,y+8,435,108)
for i,k,l,c in [(0,'v','Valence',blue),(1,'c','Conduction',rust)]:
    t=[S['center']]+S[k]
    ax.semilogy(range(len(t)),[r['edge_residual'][i] for r in t],'-o',ms=4,lw=1.6,label=l,color=c)
ax.axhline(1e-8,ls='--',lw=.85,color=green,label='Acceptance limit')
ax.set(xticks=range(1+max(len(S['v']),len(S['c']))),xlabel='Recenterings after the common anchor',ylabel='Residual (eV)')
ax.legend(frameon=False,ncol=1,fontsize=8,loc='lower left')
y+=164
y=para(y,'On the second update the existing routine rejected both edges at its 10⁻¹² time-reversal threshold. The separate bordered solve met the same threshold. After three updates its worst target residual was 4.45 × 10⁻¹⁵ eV or less. The opposite edges remain inaccurate. Full-size linear solves are still required.',9.9)+10
end(y,'schur_trial.py and schur_trial.json    •    production status is logged at every attempted anchor')
y=begin('06    /    WHAT IS EXACT','Count states before accepting their energies','A different partition makes the periodicity useful. In a suitable Bloch gauge all wavevector dependence resides in the contact block A(k). D now denotes the physical interior. R connects the boundary to the interior. Both D and R are independent of k.')
y=math(y,r'$S_k(t)=A(k)-tI-R^\dagger(D-tI)^{-1}R,\quad N_k(t)=n_-(D-tI)+n_-(S_k(t)).$',11.3)
y=para(y,'N counts eigenvalues strictly below t. Block elimination by congruence preserves the number of negative eigenvalues. The difference N(b) − N(a) counts the interval when neither endpoint is a level. Include both signs of every 2 × 2 pivot. A determinant sign alone loses even multiplicities. [3]')+16
y=table(y,['1.0 nm at Γ','Interior negatives','Contact negatives','Total below t'],[
['−0.60 eV','810','178','988'],['+0.16 eV','814','180','994'],['+0.92 eV','816','184','1,000']], [54,180,329,470],24)
y=section(y,'Where the twelve states went','There are six occupied-side and six empty-side levels in the interval at Γ. The difference of contact counts alone is only six. The interior count changes by six as well. This arithmetic alone cannot assign individual levels to spatial regions.')
y=section(y,'Recover the levels without computing the entire spectrum','Apply the shifted inverse at σ = 0.16 eV to a block of eight independent vectors. Nearby levels become large in magnitude after the transform. Orthogonalize twice, grow the basis in blocks, diagonalize the projected inverse and map each eigenvalue μ back to E = σ + 1/μ. Validate each lifted state against the original matrix.')
y=math(y,r'$Z=(D-\sigma I)^{-1}R,\quad x_B=S_k(\sigma)^{-1}(b_B-Z^\dagger b_I),\quad x_I=(D-\sigma I)^{-1}b_I-Zx_B.$',10.7)
y=section(y,'Which work is saved','The three large factorizations at the two endpoints and the target shift can each be shared across k for this cell. Interior solves still occur for every block. Near a singular pivot, refuse the count, repartition or bracket safely with a full solver. Keep any ambiguous endpoint unresolved until the interval convention is restored.')
end(y,'counts.py and adaptive.py    •    Hermitian indefinite factorization    •    reciprocal condition estimate cutoff 10⁻¹²')
y=begin('07    /    FULL-SPECTRUM CROSS-CHECK','Two ways a solver can look right and be wrong','I checked all ordered levels in the interval and the nearest edge on either side of the shift against complete dense eigenvalue lists. The dense lists and the candidate use the same physical Hamiltonian. This isolates numerical error.')
rows=[]
for j,r in enumerate(allruns):
    rows.append([f"{r['w']:.1f}",['Γ','X','M','K₁','Γ','X','M','K₁','K₂ + Δ'][j],str(r['expected'][0])+' + '+str(r['expected'][1]),
                 str(r['m']),f"{r['max_error']:.2e}",f"{r['residual']:.2e}"])
y=table(y+2,['nm','Point','Count V + C','Basis','Max |ΔE| (eV)','Max residual (eV)'],rows,[55,112,180,270,337,449],19)
y=annotate(y,'X = (½, 0), M = (½, ½), K₁ = (0.173, 0.293), K₂ = (0.223, 0.109) in fractional reciprocal coordinates, with z = 0. Δ adds 50 meV to all contact diagonals. At M for 1.0 nm the first empty state lies at 0.921349 eV, just above the interval. The edge was checked separately.')
y=section(y,'Failure A    accurate edges with missing states','My earlier gate compared two edges against the dense result. An isolated Γ calculation had four states near −0.53541478 eV. The archived 12-value solve reported three. Its maximum residual was just 1.08 × 10⁻¹⁰ eV. In (−0.60, 0.92) eV that list covered 9 of 10 levels. A second audit at the wider M point covered 8 of 10 in the separate interval (−0.70, 0.95) eV. The original edge results stand. Those lists are incomplete for the stated windows.')
y=section(y,'Failure B    the right count with inaccurate states','The wider Γ solve already returned 12 candidates at basis size 64. Its largest residual was 0.223 eV. At 224 it fell to 7.87 × 10⁻¹¹ eV. A small residual only places an energy near some exact level. A correct total alone cannot exclude duplicated or misplaced levels. Require orthogonality and ordered or subinterval comparisons too.')
y=annotate(y,'The eight base cases cover 70 level occurrences. The extra perturbation covers eight more. Maximum orthogonality defect across all nine cases was below 1.3 × 10⁻¹³ in Frobenius norm. The additional test probes the same material and topology. A blind transfer benchmark remains open.')
end(y,'gate0.py    •    archived input prior.json    •    ref*.npy    •    adaptive*.json    •    challenge/')
y=begin('08    /    CODE AND TRAINING','Where learning enters the proposed tool','The inspected code implements several approaches. Each has its own output and evidence requirement. The numerical repairs on the preceding pages used no trained model.')
y=table(y+5,['Operation in v2.2.1','What it can return'],[
['KPM moments','An approximate density or local spectral trace at finite resolution.'],
['Chebyshev filtering','Selected vectors in a target band after projection and iteration.'],
['Local Schur expansion','An energy-local approximation in retained spinor coordinates.'],
['Reduced matrix solver','All levels for a small reduced matrix or selected levels near a shift.'],
['Dimer surrogate','A fitted local Hamiltonian and optionally velocity blocks.']],[54,205],23)
y=section(y,'The learning path in the code','The dimer module takes atomistic monomer and dimer targets in aligned bases. It fits the monomer blocks, then the excess onsite terms and a spin-rotation-adjusted hopping block. The code uses engineered features, regularized regression and structured low-rank factors. The assembled Hamiltonian still goes to a numerical solver. I found no training record establishing a language model that predicts the global eigenvalues.')
y=section(y,'What a learned extension would have to show','Store labeled, versioned dot and neck geometries, hopping conventions, energy references, local basis rotations, exact labels, model weights and training splits. Preserve Hermiticity, the applicable time-reversal relation between k and −k, and gauge covariance. At a degeneracy compare projectors or principal angles, since individual eigenvectors can rotate freely.')
y=section(y,'A fair transfer test','Keep all rotations, k points and related cells of each parent structure in one split. Withhold entire ranges of contact area, odd or even plane count, topology and disorder. Test an unseen composition only with a justified parameter set. Compare the direct atomistic solver, bare local projection, exact local blocks and learned blocks under the same target. Measure failures and fallback frequency. Reject extrapolation outside the calibrated domain.')
y=section(y,'Cost must include the labels','Charge label generation, training, setup, memory, verification and fallback to the use case. Report the cold cost and the number of repeated solves needed to break even. If a learned stage cannot outperform a deterministic baseline at equal accuracy, drop that stage.')
end(y,'Source audit    multiscale/lora_dimer_tb.py 379–409 and 970–1025    •    wannier_patch.py 1046–1053')
y=begin('09    /    PRODUCTION DESIGN','Gate 0 goes first on every revision','Carbon and Astra can propose alternatives and challenge one another. The decision must come from rerunnable evidence. Each new proposal restarts the physical question before expensive simulations or manuscript work.')
y=section(y,'0A    Define the contract','State the observable, physical system, occupation rule, interval, multiplicities, tolerances, domain and budget. Name the smaller object, the full operations that remain, the mechanism, a failure condition and the best matched baseline. A proposal without a falsifiable mechanism returns for revision.')
y=section(y,'0B    Run four independent reviews','One reviewer challenges the physics and limiting cases. A second checks algebra, poles and missing states. A third owns independent calculations, cost and reference measurements. A fourth audits learning, transfer and provenance. Freeze the holdout before tuning. Preserve negative results and exchange proposer and challenger roles on revision.')
y=table(y+3,['Finding','Required response'],[
['No physical effect under perturbation','Check connectivity, gauge and the executed calculation.'],
['Mixing is too strong','Enlarge complete multiplets or include neck modes.'],
['Local expansion fails','Split the window, recenter or promote a nearby pole.'],
['Count or residual fails','Change block starts, grow the subspace or slice again.'],
['Accuracy passes, cost fails','Change the algorithm or withdraw the speed claim.'],
['Budget exhausted or evidence absent','Use a verified reference result or hold the claim.']],[54,258],22)
y=section(y,'0C    Do not let an average score hide a failed case','For this demonstration require exact counts, maximum ordered energy error below 1 meV, original residual below 10⁻⁸ eV and orthogonality defect below 10⁻⁸. These are review tolerances. A failed check vetoes promotion. Rank eligible proposals by matched time, memory and fallback rate. A lower score triggers a new mechanism or rollback to the last passing method.')
y=section(y,'0D    Bound the search','Use a fixed development budget, such as two revisions before fallback. Record the parent run, changed assumption, predicted outcome and observed failure. A revealed holdout becomes a regression fixture. Reserve a new blind set before the next promotion. Keep Carbon’s six local checks and independent reviews before GPU allocation and release.')
end(y,'loop.py demonstrates the transition logic    •    no external model calls, production edits or release authorization')
y=begin('10    /    NEXT MANUSCRIPT AND BENCHMARK','What would make this a methods result?','The claim worth testing is that a contact calculation can be reused across wavevectors while an independent state count decides where to expand the basis. Both the error and the end-to-end cost must be demonstrated.')
y=section(y,'Figure 1    Mechanism and failure','Show the actual two contact networks, the hopping sweep, leakage from the 16-state basis and the failure at strong coupling. Use the opposite-edge error after recentering as a negative control. Keep the exact fixed-energy calculation separate from the approximate eigenproblem.')
y=section(y,'Figure 2    Independent theory','Reconstruct the square PbSe systems of Kalesaki et al. at 4.28 and 4.89 nm, truncation 0.45. Test the Γ–M reversal with biplane parity and the ordered valley splittings. Delerue and Vanmaekelbergh give a separate, fitted honeycomb 1S comparison at a neck-to-dot ratio of 0.8. Reproduce the geometry and identify fitted parameters before comparing. [1, 2]')
y=section(y,'Figure 3    Experiment and transfer','Kavrik et al. measured local tunneling gaps of about 0.7 eV at dots and 1.1 eV at necks. Recreate the surface geometry and measurement resolution, then predict the local contrast under one onset rule. A global band gap of this small square cell is a different observable. For an internal test, lock sample IDs, microscopy, spectroscopy and uncertainty before predicting. No internal measurement is used as validation here. [4]')
y=section(y,'Figure 4    Time to a verified result','Compare to a tuned sparse block shift-invert method and a matrix-free filtered solver on identical hardware. For each system record setup, all shifts, k sweep, reconstruction, validation, peak memory and failures. Use repeated paired timings and report spread. At small numbers of k points or with large contact areas the proposed method may lose. Factorization fill can erase any advantage.')
y=section(y,'Position the contribution accurately','Single-dot bases, contact reduction, spectral slicing and residual checks have prior art. [3, 5–7] The candidate contribution is the tested workflow for these CQD structures and its measured range of validity. A priority claim would need a broader comparison.')
text(47,y,'Sources    /    select a reference to open it',10,green,True);y+=18
for label,href in [
('1    Kalesaki et al.   Phys. Rev. B 88, 115431 (2013), Fig. 9','https://doi.org/10.1103/PhysRevB.88.115431'),
('2    Delerue & Vanmaekelbergh   2D Mater. 2, 034008 (2015), Fig. 9','https://doi.org/10.1088/2053-1583/2/3/034008'),
('3    SLEPc Users Manual   Spectrum slicing and inertia, Eq. 3.16','https://slepc.upv.es/release/documentation/manual/slepc-manual.pdf'),
('4    Kavrik et al.   Nat. Commun. (2022), spatially resolved spectroscopy','https://doi.org/10.1038/s41467-022-33955-w'),
('5    Mittelstädt et al.   Linear combination of quantum dot orbitals, Fig. 2','https://arxiv.org/abs/1912.03983'),
('6    Mamaluy et al.   Phys. Rev. B 71, 245321 (2005), contact block reduction','https://doi.org/10.1103/PhysRevB.71.245321'),
('7    Lin   Localized spectrum slicing, §3.3','https://math.berkeley.edu/~linlin/publications/LSS.pdf')]:
    text(47,y,label,8.9,blue,url=href);y+=15
end(y,'P13    •    numerical proof of concept    •    performance, transfer and experimental validation remain open')
pdf.close()
