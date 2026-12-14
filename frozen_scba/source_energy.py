"""Source-energy continuity diagnostics for the consistent rational eta model.

Injection/absorption use the lesser/retarded form of the collision integral.
They are signed memory terms, not Pauli-blocked positive transition rates.
The energy coordinate is the *unshifted source* energy, as in _occupation.
"""
import numpy as np
from frozen_scba.distribution import fermi_dirac
from frozen_scba.observables import linewidth, _frozen_kernel_less


class SourceEnergyBalance:
    def __init__(self, history, energies):
        self.history=history;self.system=s=history.sys
        self.energies=np.asarray(energies,float)
        n=len(history.endpoints[False][0]);leads=len(s.lead_names)
        self.rows=np.zeros((leads+2,n),complex);self.rows[0,0]=1
        for j,a in enumerate(s.lead_names):self.rows[j+1,j+1]=s.Gamma0(a)*s.W/2
        self.rows[-1,1+leads:]=history.cache.weights
        self.initial=s.pulse_protocol=='downward'
        self.driven=not self.initial
        self.channels=[]
        frozen=s.frozen_scba();e=self.energies
        for a in s.lead_names:
            self._channel(e,fermi_dirac(e,s.beta_fc(a),s.mu_fc(a))*linewidth(s,a,e).real,
                          a,s.Delta(a) if self.initial else 0.,s.Delta(a) if self.driven else 0.)
        if s.g_q:
            f=s.g_q**2*(-1j*_frozen_kernel_less(frozen,e)).real
            self._channel(e-s.w_q,f*(frozen.N0+1),None,0.,0.)
            self._channel(e+s.w_q,f*frozen.N0,None,0.,0.)

    def _resolvent(self, biased, x):
        p,_,_,transfer=self.history.endpoints[biased]
        return transfer@(1/(x[None,:]-p[:,None]))

    def _channel(self,x,weight,lead,shift0,shift1):
        v0=self._resolvent(self.initial,x+shift0)
        v1=self._resolvent(self.driven,x+shift1)
        weight=np.real_if_close(weight)
        if np.iscomplexobj(weight):raise ValueError('Non-real source spectrum')
        self.channels.append((x,np.asarray(weight,float)/(2*np.pi),lead,shift0,shift1,v0,v1))

    def _row_evolution(self, rows, biased,t):
        p,v,inv,_=self.history.endpoints[biased]
        return ((rows@v)*np.exp(-1j*p*t))@inv

    def evaluate(self,t):
        s=self.system;e=self.energies;leads=len(s.lead_names)
        result={name:np.zeros_like(e) for name in
                ('rho','rho_leads','rho_ph','j_L','j_R','injection_ph','absorption_ph','dn_dt_analytic')}
        amplitudes={}
        square=s.pulse_protocol=='square'
        post=square and t>s.pulse_duration
        if post:
            d=s.pulse_duration;tau=t-d
            row=self._row_evolution(self.rows,False,tau)
            switched=self._row_evolution(row,True,d)
        else:row=self._row_evolution(self.rows,self.driven,t)
        for x,f,lead,shift0,shift1,v0,v1 in self.channels:
            if post:
                y=(self.rows@v0+np.exp(1j*x*tau)*(row@(v1-v0))
                   +np.exp(1j*(x*t+shift1*d))*(switched@(v0-v1)))
            else:y=self.rows@v1+np.exp(1j*(x+shift1)*t)*(row@(v0-v1))
            a=y[0];rho=f*abs(a)**2
            injection=-2*f*a.imag
            absorption=-2*f*np.imag(a.conjugate()[None,:]*y[1:])
            result['rho']+=rho
            result['rho_ph' if lead is None else 'rho_leads']+=rho
            result['absorption_ph']+=absorption[-1]
            if lead is None:result['injection_ph']+=injection
            else:amplitudes[lead]=a.copy()
            for j,alpha in enumerate(s.lead_names):
                result['j_'+alpha]+=(injection if lead==alpha else 0)-absorption[j]
            # Independently use the dot equation, not subtraction of fluxes.
            biased=self.driven if not post else False
            m00=s.e_0+self.history.cache.sigma_H+(s.DELTA if biased else 0)-1j*self.history.dot_broadening
            delta=shift1 if not post else shift0
            da=1j*(x+delta-m00)*a-1j*np.sum(y[1:],axis=0)-1j
            result['dn_dt_analytic']+=2*f*np.real(a.conjugate()*da)
        result['R_ph']=result['absorption_ph']-result['injection_ph']
        result['R_eta']=2*self.history.dot_broadening*result['rho']
        result['R_analytic']=sum(result['j_'+a] for a in s.lead_names)-result['dn_dt_analytic']
        result.update({'A_'+a:value for a,value in amplitudes.items()})
        return result
