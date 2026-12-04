"""One-way interface. Local syndrome strings and the message are integers, low bit first."""

import heapq

from functools import lru_cache

from src.stage1_exact_theory.parche import graph,fold

class Frontera:
    def __init__(self,L,m,solver='pares'):
        if L<2 or m<3 or solver not in ('pares','blossom'):
            raise ValueError('Se requiere L>=2, m>=3 y solver pares o blossom.')
        self.L,self.m,self.mid,self.solver=L,m,m//2,solver
        self.width=L-1
        self.seam_mask=(1<<self.width)-1
        edges,self.syndrome,_=graph(L,m)
        self.frame=sum(item[2]<<i for i,item in enumerate(edges))
        self.scale=1<<len(edges)
        self.adjacency={}
        for side in ('A','B'):
            adj={-1:[]}
            def node(point):
                col,row=point
                if col<0 or col>=L-1 or row==self.mid:
                    return -1
                return row*self.width+col
            for i,(ends,owner,_,_) in enumerate(edges):
                if owner!=side:
                    continue
                a,b=map(node,ends)
                if a==b:
                    continue
                adj.setdefault(a,[]).append((b,i))
                adj.setdefault(b,[]).append((a,i))
            self.adjacency[side]=adj

    @staticmethod
    def check(word,width):
        if not isinstance(word,int) or word<0 or word.bit_length()>width:
            raise ValueError('Registro fuera de rango.')

    @lru_cache(maxsize=4096)
    def distances(self,side,source):
        adj=self.adjacency[side]
        dist={source:0};paths={source:0};queue=[(0,source)]
        while queue:
            cost,v=heapq.heappop(queue)
            if cost!=dist[v]:
                continue
            for w,i in adj[v]:
                step=self.scale+(1<<i)
                if w not in dist or cost+step<dist[w]:
                    dist[w]=cost+step
                    paths[w]=paths[v]^(1<<i)
                    heapq.heappush(queue,(cost+step,w))
        return dist,paths

    @lru_cache(maxsize=8192)
    def corregir(self,side,word):
        if side not in self.adjacency:
            raise ValueError('Módulo desconocido.')
        start=0 if side=='A' else self.mid+1
        nr=self.mid if side=='A' else self.m-self.mid-1
        self.check(word,nr*self.width)
        terminal=[start*self.width+i for i in range(word.bit_length()) if (word>>i)&1]
        if len(terminal)%2:
            terminal.append(-1)
        if not terminal:
            return 0
        distances=[self.distances(side,i) for i in terminal]
        def pair_cost(i,j):return distances[i][0][terminal[j]]
        def pair_mask(i,j):return distances[i][1][terminal[j]]
        if self.solver=='blossom':
            import networkx as nx
            g=nx.Graph()
            for i in range(len(terminal)):
                for j in range(i):
                    g.add_edge(i,j,weight=pair_cost(i,j))
            pairs=nx.min_weight_matching(g,weight='weight')
            if len(pairs)*2!=len(terminal):
                raise RuntimeError('No se cubrieron todos los terminales.')
            pattern=0
            for i,j in pairs:
                pattern^=pair_mask(i,j)
            return pattern
        @lru_cache(None)
        def best(mask):
            if not mask:
                return 0,0
            low=mask&-mask;i=low.bit_length()-1;remaining=mask^low
            candidates=remaining;winner=None
            while candidates:
                bit=candidates&-candidates;j=bit.bit_length()-1
                cost,pat=best(remaining^bit)
                proposal=(cost+pair_cost(i,j),pat^pair_mask(i,j))
                if winner is None or proposal<winner:
                    winner=proposal
                candidates^=bit
            return winner
        return best((1<<len(terminal))-1)[1]

    def contribution(self,side,local):
        patch=self.corregir(side,local)
        seam=(fold(patch,self.syndrome)>>(self.mid*self.width))&self.seam_mask
        return seam,(patch&self.frame).bit_count()%2

    def emitir(self,sindrome_superior,mitades_a):
        self.check(mitades_a,self.width)
        seam,frame=self.contribution('A',sindrome_superior)
        return (seam^mitades_a)|(frame<<self.width)

    def decidir(self,sindrome_inferior,mitades_b,mensaje):
        self.check(mitades_b,self.width);self.check(mensaje,self.L)
        seam,frame=self.contribution('B',sindrome_inferior)
        syndrome=(mensaje&self.seam_mask)^mitades_b^seam
        row=0;bit=0
        for i in range(self.width):
            bit^=(syndrome>>i)&1
            row|=bit<<(i+1)
        opposite=((1<<self.L)-1)^row
        chosen=min((row,opposite),key=lambda x:(x.bit_count(),x))
        return (mensaje>>self.width)^frame^(chosen&1)
