"""Paired adjacent-block bootstrap. Rerank at the replicate's own 90% quota."""
import numpy as np,hashlib
from pathlib import Path

def ci(x):
    return np.quantile(x,[.025,.975]).tolist()
def summarize(pred,score,y,tie,blocks,seed,comparisons,strata=None,T=None,return_draws=False):
    blocks=np.asarray(blocks);n=len(y);B=int(max(blocks))+1;size=np.bincount(blocks)
    rng=np.random.default_rng([32020261,seed,7]);strata=np.zeros(B,int) if strata is None else np.asarray(strata)
    w=np.zeros((2000,B),np.int32)
    for st in np.unique(strata):
        ids=np.flatnonzero(strata==st);w[:,ids]=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=len(w))
    total=w@size;quota=(9*total+9)//10;take=(9*n+9)//10
    rr={};draw={};diff={}
    for key,z in pred.items():
        err=(z!=y).astype(np.uint8);sc=score[key];assert not np.isnan(sc).any()
        order=np.lexsort((tie,-sc));rblock=blocks[order];re=err[order]
        bad=np.bincount(blocks,weights=err,minlength=B).astype(int)
        # Small rank checkpoints plus at most 64 weighted observations per replicate.
        step=64
        ix=np.arange(n)//step;tiles=ix[-1]+1
        flat=ix*B+rblock
        counts=np.bincount(flat,minlength=tiles*B).reshape(tiles,B)
        wrong=np.bincount(flat,weights=re,minlength=tiles*B).reshape(tiles,B)
        def prefixes(v):return np.vstack((np.zeros(B,np.int32),np.cumsum(v,axis=0,dtype=np.int32)))
        cnt,wr=prefixes(counts),prefixes(wrong)
        def dot(prefix,index):return np.einsum('ij,ij->i',prefix[index],w,dtype=np.int64)
        lo=np.zeros(len(w),int);hi=np.full(len(w),tiles)
        while np.any(hi-lo>1):
            mid=(hi+lo)//2;enough=dot(cnt,mid)>=quota;hi=np.where(enough,mid,hi);lo=np.where(enough,lo,mid)
        remains=quota-dot(cnt,lo);idx=lo[:,None]*step+np.arange(step);valid=idx<n;idx=np.minimum(idx,n-1)
        mult=w[np.arange(len(w))[:,None],rblock[idx]]*valid
        accept=np.clip(remains[:,None]-(np.cumsum(mult,axis=1)-mult),0,mult)
        assert np.array_equal(accept.sum(axis=1),remains)
        draws={'100':(w@bad)/total,'90':(dot(wr,lo)+(accept*re[idx]).sum(axis=1))/quota}
        rows={}
        for a,k in [('100',n),('90',take)]:
            e=int(re[:k].sum());v=e/k
            rows[a]=dict(errors=e,accepted=k,risk=v,ci95=ci(draws[a]))
            if T:
                def eps(x):return None if x>.5 else float(-.5*np.expm1(np.log1p(-2*x)/T)) if x<.5 else .5
                rows[a]['epsilon']=eps(v)
                rows[a]['epsilon_ci95']=[eps(x) for x in rows[a]['ci95']]
        rr[key]=rows;draw[key]=draws
        rr[key]['pred_sha256']=hashlib.sha256(np.asarray(z,dtype='u1').tobytes()).hexdigest()
    for left,right in comparisons:
        diff[left+' minus '+right]={a:dict(difference=rr[left][a]['risk']-rr[right][a]['risk'],ci95=ci(draw[left][a]-draw[right][a])) for a in ('100','90')}
    result=dict(methods=rr,paired=diff,block_sizes=size.tolist(),replicates=2000)
    return (result,draw) if return_draws else result
def summary(rows,path):
    lines=['Cell | Method | bits | compression | R100 % [95% CI] | R90 % [95% CI] | equivalent epsilon100/90 %']
    for cell,r in rows.items():
        for k,v in r['methods'].items():
            def fmt(a):
                q=v[a];return f"{100*q['risk']:.4f} [{100*q['ci95'][0]:.4f}, {100*q['ci95'][1]:.4f}]"
            eps='/'.join('NA' if v[a].get('epsilon') is None else f"{100*v[a]['epsilon']:.4f}" for a in ('100','90'))
            lines.append(f"{cell} | {k} | {v['bits']} | {v.get('compression')} | {fmt('100')} | {fmt('90')} | {eps}")
        for k,v in r['paired'].items():
            lines.append(cell+' | '+k+' | '+ ' / '.join(f"{100*v[a]['difference']:.4f} [{100*v[a]['ci95'][0]:.4f}, {100*v[a]['ci95'][1]:.4f}] pp" for a in ('100','90')))
    Path(path).write_text('\n'.join(lines)+'\n',encoding='utf8')


def report_notes(result,path,blue):
    path=Path(path)
    common=(
        "Bipartición virtual en software de los detectores de un procesador monolítico. "
        "Las mitades Bell son máscaras clásicas sintéticas. Cada comparación utiliza los mismos disparos. "
        "Los bits son bits lógicos del paquete de A a B, sin contar el relleno del último byte. "
        "Los intervalos son percentiles del 95 % de 2.000 remuestreos emparejados de bloques adyacentes de hasta "
        "1.000 filas en el orden de los archivos. En cada réplica se reordena la confianza y se aceptan ceil(0,90 N) "
        "disparos con desempate público independiente; al 100 % entran todos. Son intervalos marginales por "
        "contraste, sin corrección por comparaciones múltiples.\n")
    if blue:
        lead=("Átomos neutros · Bluvstein et al., Nature 649, 39–46. DOI 10.1038/s41586-025-09848-5. "
              "Datos y scripts CC BY 4.0 de Zenodo 15685795. Los valores 2 indican pérdida física señalizada, "
              "además del ruido Pauli. Cuatro rondas; se agregan los cuadrantes d=3 por base y se remuestrea "
              "dentro de cada archivo, conservando el último bloque corto. No se conoce un emparejamiento entre "
              "cuadrantes ni entre distancias. Las tasas por ronda son equivalentes: epsilon=(1-(1-2R)^(1/4))/2. "
              "En cobertura selectiva describen el bloque retenido; no se observó un fallo por ronda. "
              "Lambda divide epsilon en d=3 por epsilon en d=5; su intervalo combina réplicas independientes "
              "por distancia, emparejadas entre métodos en cada distancia.\n\n"
              "Corte simétrico según la orientación del observable. En X se usa el eje x y en Z el eje y. "
              "Sobre el eje elegido, c=(d-2)/2, A observa coordenadas menores que c, B mayores que c y los "
              "detectores sobre c se comparten. Las banderas de lecturas de coordenada <=c pertenecen a A. "
              "En d=5 hay 29 detectores en A, 19 en la costura, 48 en B y 24 bits duros en ambas bases. "
              "Como control histórico, con corte x en d5Z, Frontier tuvo 1.335/5.834 errores sin banderas "
              "y 1.045/5.834 con ellas a cobertura total (22,88 % y 17,91 %). "
              "El observable de salida es la paridad de la fila central "
              "(X) o columna central (Z) de datos finales, relativa a la referencia sin ruido del circuito. "
              "El valor perdido se codifica inicialmente en cero en todos los métodos.\n\n"
              "Los pesos Pauli provienen del circuito XZZX y de DEFAULT_NOISE_PARAMS publicados. Para una lectura "
              "perdida se añade un interruptor equiprobable de coste cero cuya columna de detectores y paridad "
              "lógica se obtiene cambiando ese bit en el conversor del circuito. MWPM enumera las completaciones "
              "de los bits señalizados y minimiza por sector sobre el DEM descompuesto. Es un modelo de la "
              "incertidumbre de lectura. El instante de pérdida dentro de una ronda y la propagación por puertas "
              "posteriores quedan sin modelar. BP+OSD conserva las hipercolumnas Pauli y decodifica una sola vez el síndrome con "
              "min-sum escalado a 0,75, hasta 100 iteraciones y OSD-CS de orden 4. Se verifica el síndrome de "
              "la solución y se calcula su paridad lógica aparte. Al 90 % se priorizan correcciones de menor coste, "
              "una puntuación heurística fijada antes de evaluar etiquetas. Se incluyen los resultados de ambos métodos.\n\n"
              "Frontier envía contactos enmascarados y un marco. La versión señalizada elige la completación "
              "mínima local de A y transmite un bit por bandera pública de interfaz: lecturas de A sobre el plano "
              "o con soporte en detectores retenidos de B/costura. B repondera sus propias lecturas y las banderas "
              "recibidas. Una lectura compartida con soporte en A puede relajarse de nuevo en la proyección de B; "
              "el marco de esa lectura ya se asignó a A. Esta es una aproximación modular explícita. Half conserva "
              "la mitad inferior de las líneas a lo largo del corte. Half, Vote y Zero con banderas usan únicamente "
              "pérdidas propias de B, sin bits de bandera adicionales. Vote mantiene fijo el voto de A. "
              "La columna de compresión divide los bits Global bare o Global flagged según las banderas usadas; "
              "el JSON incluye ambas referencias para cada fila. Las tres probabilidades de pérdida de la tabla "
              "son por lectura ancilla, por lectura final de datos y por disparo con una o más pérdidas.\n\n")
        details=['Pérdidas físicas y coste del paquete Frontier señalizado',
                 'Celda | Ancilla | Datos | Disparos con pérdida | contactos + marco + banderas']
        for key,row in result['cells'].items():
            s=row['seam'];l=row['loss']
            vals=[f"{l[x]['count']}/{l[x]['total']} ({100*l[x]['rate']:.3f} %)" for x in ('ancilla','data','any')]
            details.append(f"{key} | "+' | '.join(vals)+f" | {s['contacts']} + 1 + {s['flags']}")
        details+=['','Supresión entre distancias · Lambda e IC 95 %','Base | Método | Lambda100 [IC] | Lambda90 [IC]']
        for b,vals in result['suppression'].items():
            for k,rat in vals.items():
                def fmt(a):
                    low,high=result['suppression_ci95'][b][k][a]
                    return f"{rat[a]:.3f} [{low:.3f}, {high:.3f}]"
                details.append(f"{b} | {k} | {fmt('100')} | {fmt('90')}")
        details+=['','BP+OSD por archivo | convergencias BP/N | iteraciones medias | segundos | µs/disparo']
        for k,q in result['files'].items():
            v=q['bp'];details.append(f"{k} | {v['bp_converged']}/{v['decode_calls']} | {v['mean_bp_iterations']:.2f} | {v['seconds']:.3f} | {1e6*v['seconds']/q['n']:.1f}")
    else:
        lead=("Willow y control simulado Stim. Hardware: Google Quantum AI, Zenodo 13273331. Se usa sin reajuste "
              "el DEM público de G3-20a, cuyo prior fue optimizado originalmente por Google mediante RL. No se "
              "entrenó ningún modelo. Stim usa 200.000 disparos por p (0,003 y 0,005), d=T=11, "
              "con ruido uniforme, semillas 11842026 y 11842027 respectivamente y lotes de 1.000. El segundo "
              "punto usa el circuito del control histórico de G3-19d (R90 de 0,838 % y 0,004 %).\\n\\n"
              "Conf1/2/4 conserva la decisión dura. El techo se fijó a priori en 8 nats para Willow y 12 para "
              "Stim. Los códigos inferiores usan puntos medios; el superior representa infinito y deja intacta "
              "la brecha de B, incluso si B tiene brecha infinita. Los contactos libres permiten que un cambio "
              "de marco local se resuelva cerca de una esquina con pocas aristas. La brecha de A no mide por sí "
              "sola la distancia del parche. El efecto sobre la retención se evalúa disparo a disparo.\\n\\n"
              "S2-full transmite los contactos óptimos de A para cada marco y una penalización entera de 0 a 15 "
              "nats. S2-sparse añade al paquete duro el índice de un contacto y la misma penalización. Con P "
              "contactos, el código P indica dos o más cambios: B conserva decisión y brecha duras. P+1 indica "
              "cero cambios: B compara el mismo vector de contactos con el marco opuesto y la penalización. "
              "Los códigos 0 a P-1 cambian el contacto designado. Los paquetes sparse y full cuestan "
              "b_duro+ceil(log2(P+1))+4 y 2*b_duro+3 bits en estas tres geometrías. B minimiza el coste "
              "combinado por sector y la brecha ordena la retención. En un empate final se conserva la decisión "
              "dura. La simulación es un control independiente de los registros de hardware.\\n\\n")
        details=['Contactos alternativos por disparo | cero | uno | dos o más (respaldo duro)']
        for key,row in result['cells'].items():
            q=row['contact_changes']
            details.append(f"{key} | {q['zero']} | {q['one']} | {q['fallback']}")
    path.write_text(lead+common+'\n'+path.read_text(encoding='utf8')+'\n'+'\n'.join(details)+'\n',encoding='utf8')
