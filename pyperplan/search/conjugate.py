

# Note: Do not overtrust the formula in the comments.

from numbers import Number
from abc import abstractmethod
from dataclasses import dataclass
from typing import Optional
from functools import cached_property

import scipy
import math
import numpy as np
from scipy.special import betainc
from sympy.functions.special.gamma_functions import uppergamma

class Distribution:
    @abstractmethod
    def sample(self,rng=None):
        """Samples a value from the hierarchical model."""
        raise NotImplementedError
    @abstractmethod
    def maximum_likelihood_predictive(self):
        """Returns a scipy.stats random variable"""
        raise NotImplementedError
    @abstractmethod
    def posterior_predictive(self):
        """Returns a scipy.stats random variable"""
        raise NotImplementedError
    @abstractmethod
    def __add__(self):
        """Merges two distributions of the same class."""
        raise NotImplementedError
    def __repr__(self):
        s = f"{self.__class__.__name__}("
        for k, v in dataclasses.asdict(self):
            s += f"'{k}'={v}"
        s += ")"
        return s
    pass



@dataclass
class GaussianConjugate(Distribution):
    """
    A conjugate prior distribution for a Gaussian distribution with an unknown mean and an unknown variance.

    This one has various names in the Bayesian statistics:
    Normal-Scaled-Inverse-Chi^2, Normal-Inverse-Gamma, or Normal-Gamma with precision \tau^2 = 1/sigma^2.

    Normal-Scaled-Inverse-Chi^2 distribution with empirical variance var' and mean mu'

       x ~ N( mu, var ),
       mu ~ N( mu', var/n_1 ),
       var ~ Scaled-InvX^2( n_2, var' ).

    or Normal-Inverse-Gamma distribution:

       x ~ N( mu, var ),
       mu ~ N( mu', var/n_1 ),
       var ~ Inv-Gamma( n_2/2, n_2 var' / 2 ).


    or Normal-Gamma with precision tau^2 = 1/var = 1/sigma^2:
       x ~ N(mu, 1/tau^2),
       mu ~ N(mu', 1/(tau^2 n_1) ),
       tau^2 ~ Gamma( n_2/2, n_2 tau'^2 /2 ).

    They are defined with two prior parameters for pseudocounts (n1 and n2),
    but this implementation assumes that they have the same value (n1 = n2).
    This means that the prior distributions of mu and sigma have the same amount of confidence
    (larger pseudocount n = more pseudo samples and more confidence).
    """
    n : Optional[Number] = None
    mu : Optional[Number] = None
    sigma2 : Optional[Number] = None
    def __add__(self,other):
        # posterior update
        n1, m1, v1 = self.n, self.mu, self.sigma2
        n2, m2, v2 = other.n, other.mu, other.sigma2
        return GaussianConjugate(
            n1 + n2,
            (m1 * n1 + m2 * n2) / (n1+n2),
            (v1 * n1 + v2 * n2 + (n1*n2)/(n1+n2)*(m1-m2)**2)/(n1+n2))

    def __sub__(self,other):
        # posterior retraction
        n1, m1, v1 = self.n, self.mu, self.sigma2
        n2, m2, v2 = other.n, other.mu, other.sigma2
        return GaussianConjugate(
            n1 - n2,
            (m1 * n1 - m2 * n2) / (n1-n2),
            (v1 * n1 - v2 * n2 - (n1*n2)/(n1-n2)*(m1-m2)**2)/(n1-n2))

    def sample(self,rng=None):
        sigma2 = scipy.stats.invgamma(a=self.n/2 , scale=(self.n*self.sigma2)/2  ).rvs(random_state=rng)
        mu     = scipy.stats.norm(loc=self.mu    , scale=math.sqrt(sigma2/self.n)).rvs(random_state=rng)
        x      = scipy.stats.norm(loc=mu         , scale=math.sqrt(sigma2)       ).rvs(random_state=rng)
        return x

    def maximum_likelihood_predictive(self):
        return scipy.stats.norm(loc=self.mu, scale=math.sqrt(self.sigma2))

    def posterior_predictive(self):
        return scipy.stats.norm(loc=self.mu, scale=math.sqrt(self.sigma2*(self.n+1)/(self.n+2)))

    @classmethod
    def from_samples(cls, data, var0, self=None):
        if len(data) == 1:
            var = var0
        else:
            # Gelman's proof [1] assumes prior independence,
            # which reduces the dimension of sigma in the improper prior by 1.
            # As a result, the sufficient statistics used is an unbiased variance,
            # which would necessitates ddof = 1.
            # var = np.var(data,ddof=1) # note: ddof=1 -- sample variance

            # However, since we don't assumethe independence, this does not happen,
            # and we proved that we can use biased variance.
            var = np.var(data)

            # [1] p.64-65 in Bayesian Data Analysis, Third edition (with errors fixed as of 15 February 2021)

            if var == 0.0:
                var = var0
        if self is None:
            self = object.__new__(cls)
        self.__init__(n = len(data),
                      mu = np.mean(data),
                      sigma2  = var)
        return self
    pass


@dataclass
class GaussianMaxConjugate(GaussianConjugate):
    """
    An alternative posterior update for Gaussian that
    *approximately* obtains the close-form solution for max(X,Y) ~ N(mu3, sigma3),
    where X ~ N(mu1,sigma1), Y ~ N(mu2,sigma2).

    See Clarke et al, 1961. and Tesauro et al, 2010.
    Following Tesauro, this is further simplified to assume that the correlation \rho is zero.
    """
    def __add__(self,other):
        n1, m1, v1 = self.n, self.mu, self.sigma2
        n2, m2, v2 = other.n, other.mu, other.sigma2

        # vm = v1 - 2 * ro * math.sqrt(v1 * v2) + v2
        vm = v1 + v2
        sm = math.sqrt(vm)
        alpha = (m1-m2)/sm

        phi_alpha = scipy.stats.norm().pdf(alpha)
        Phi_alpha = scipy.stats.norm().cdf(alpha)
        F1_alpha  = alpha * Phi_alpha + phi_alpha
        F2_alpha  = alpha * alpha * Phi_alpha * ( 1-Phi_alpha ) + (1-2*Phi_alpha) * alpha * phi_alpha - phi_alpha * phi_alpha

        return GaussianMaxConjugate(
            n1 + n2,
            m2 + sm * F1_alpha,
            v2 + (v1 - v2) * Phi_alpha + vm * F2_alpha)


@dataclass
class GaussianMinConjugate(GaussianConjugate):
    """
    An alternative posterior update for Gaussian that
    *approximately* obtains the close-form solution for min(X,Y) ~ N(mu3, sigma3),
    where X ~ N(mu1,sigma1), Y ~ N(mu2,sigma2).

    See Clarke et al, 1961. and Tesauro et al, 2010.
    Following Tesauro, this is further simplified to assume that the correlation \rho is zero.

    Since max(-X,-Y) ~ N(-mu3, sigma3),
    we reduce this to GaussianMaxConjugate by -X ~ N(-mu1,sigma1), -Y ~ N(-mu2,sigma2).

    """
    def __add__(self,other):
        _self  = GaussianMaxConjugate(self.n, -self.mu, self.sigma2)
        _other = GaussianMaxConjugate(other.n, -other.mu, other.sigma2)
        negmax = _self + _other
        return GaussianMinConjugate(negmax.n, -negmax.mu, negmax.sigma2)


@dataclass
class GaussianMinMeanConjugate(GaussianConjugate):
    """
    An alternative posterior update for Gaussian that
    assumes min(X,Y) = Z, where
    Z = argmin_{Z in {X,Y}} E[X]
    and X ~ N(mu1,sigma1), Y ~ N(mu2,sigma2).

    In other words, if mu1<mu2, Z ~ N(mu1, sigma1), otherwise Z ~ N(mu2, sigma2).
    Note that the count n must be propagated.

    This is used by UCT* in Shulte, Keller SoCS 2014.
    """
    def __add__(self,other):
        # posterior update
        n1, m1, v1 = self.n, self.mu, self.sigma2
        n2, m2, v2 = other.n, other.mu, other.sigma2

        if m1 < m2:
            return GaussianMinMeanConjugate(n1 + n2, m1, v1)
        else:
            return GaussianMinMeanConjugate(n1 + n2, m2, v2)


@dataclass
class BernoulliConjugate(Distribution):
    """
    A conjugate prior distribution for a Bernoulli distribution with an unknown success probability.

    It is equivalent to a Beta distribution.

    b ~ Bernoulli(p)
    p ~ Beta(a, b)  where alpha, beta are empirical success / failures.

    """
    a : Optional[Number] = None
    b : Optional[Number] = None
    def __add__(self,other):
        # posterior update
        a1, b1 = self.a, self.b
        a2, b2 = other.a, other.b
        return BernoulliConjugate(a1 + a2, b1 + b2)

    def __sub__(self,other):
        # posterior update
        a1, b1 = self.a, self.b
        a2, b2 = other.a, other.b
        return BernoulliConjugate(a1 - a2, b1 - b2)

    def sample(self,rng=None):
        p = scipy.stats.beta(self.a, self.b).rvs(random_state=rng)
        x = scipy.stats.bernoulli(p).rvs(random_state=rng)
        return x

    def maximum_likelihood_predictive(self):
        pass

    def posterior_predictive(self):
        pass

    pass


@dataclass
class CategoricalConjugate(Distribution):
    """
    A conjugate prior distribution for a Categorical distribution with an unknown class probability.

    It is equivalent to a Dirichlet distribution.

    c ~ Categorical(p)
    p ~ Dirichlet(a)  where a is a vector of empirical counts of each category.

    """
    a : Optional[list[Number]] = None
    def __add__(self,other):
        # posterior update
        a1 = self.a
        a2 = other.a
        return CategoricalConjugate(
            [ a1i + a2i
              for a1i, a2i in zip(a1,a2) ])

    def __sub__(self,other):
        # posterior update
        a1 = self.a
        a2 = other.a
        return CategoricalConjugate(
            [ a1i - a2i
              for a1i, a2i in zip(a1,a2) ])

    def sample(self,rng=None):
        p = scipy.stats.dirichlet(self.a).rvs(random_state=rng)
        c = scipy.stats.multinomial(n=1,p=p[0]).rvs(random_state=rng)
        return c

    def maximum_likelihood_predictive(self):
        pass

    def posterior_predictive(self):
        pass

    pass


@dataclass
class UniformConjugate(Distribution):
    """
    A conjugate prior distribution for a Uniform distribution with an unknown upper/lower bounds.

    It is equivalent to a Pareto distribution.

    x ~ Uniform(u-w, u)
    u ~ Pareto(n, u')
    w ~ Pareto(n, w')

    where

    u' is an empirical max
    l' is an empirical min
    w' is an empirical max width = u'-l'

    """
    n : Optional[Number] = None
    u : Optional[Number] = None
    l : Optional[Number] = None
    w0 : Optional[Number] = None
    def __add__(self,other):
        # posterior update
        n1, u1, l1, w0 = self.n, self.u, self.l, self.w0
        n2, u2, l2 = other.n, other.u, other.l
        return UniformConjugate(
            n1 + n2,
            max(u1, u2),
            min(l1, l2),
            w0)

    def __sub__(self,other):
        # posterior update
        n1, u1, l1, w0 = self.n, self.u, self.l, self.w0
        n2, u2, l2 = other.n, other.u, other.l
        if u1 == u2:
            raise NotImplemented() # it is impossible to deduce the old value
        if u1 < u2:
            raise ValueError() # something is wrong. u2 should be less than u1 if other represents a subset
        if l1 == l2:
            raise NotImplemented() # it is impossible to deduce the old value
        if l1 < l2:
            raise ValueError() # something is wrong. u2 should be less than u1 if other represents a subset
        return UniformConjugate(n1 - n2, u1, l1, w0)

    def sample(self,rng=None):
        ## posterior w does not follow a pareto distribution! (unless disjoint prior)
        #
        # u = scipy.stats.pareto(loc=self.u, b=self.n).rvs(random_state=rng)
        # w = scipy.stats.pareto(loc=self.width, b=self.n).rvs(random_state=rng)
        # x = scipy.stats.uniform(loc=u-w, scale=w).rvs(random_state=rng)
        # return x
        pass

    def maximum_likelihood_predictive(self):
        return scipy.stats.uniform(loc=self.l, scale=self.u-self.l)

    def posterior_predictive(self,independent=False):
        if independent:
            # assuming independent prior
            w = (self.u-self.l)*(self.n+1)/self.n
            return scipy.stats.uniform(loc=self.u-w,scale=w)
        else:
            r = (self.u-self.l)/self.w0
            rinv = 1/r
            w = (r*betainc(self.n+2,0,rinv)-betainc(self.n+1,0,rinv)) / (r*betainc(self.n+1,0,rinv)-betainc(self.n,0,rinv)) / self.w0
            return scipy.stats.uniform(loc=self.u-w,scale=w)


    @classmethod
    def from_samples(cls, data, w0, self=None):
        if len(data) == 0:
            # all data points are below the threshold. such a node should be pruned.
            u = -float("inf")
            l =  float("inf")
        elif len(data) == 1:
            m = data[0]
            width = w0
            u = m + width/2
            l = m - width/2
        else:
            u = max(data)
            l = min(data)
            width = u-l
            if width == 0.0:
                m = u
                width = w0
                u = m + width/2
                l = m - width/2
        if self is None:
            self = object.__new__(cls)
        self.__init__(n = len(data),
                      u = u,
                      l = l,
                      w0 = w0)
        return self
    pass


@dataclass
class PowerConjugate(Distribution):
    """
    A conjugate prior distribution for a Power distribution with an unknown upper bound.
    This is a more general case of Uniform distribution (uniform is obtained by b = 1).
    The lower bound is assumed to be 0, therefore the data must be shifted beforehand.

    x ~ Power(u, a)
    u ~ Pareto(a * n_1, u')
    a ~ Gamma(n_2, - n_2 * log pi')

    where

    u'  is an empirical max
    pi' is an empirical product of samples relative to the max u

    n_1 and n_2 can be different, but we assume n_1 = n_2

    Posterior predictive satisfies log(u/x)+B ~ Pareto.
    Thus, the posterior predictive requires a log transformation to compute,
    therefore lacks an explicit distribution.

    Since Power is a special case of Generalized Pareto distribution with xi < 0,
    the MLE of log_geo of Power is equivalent to hill's estimator.
    However, be careful about the reversed direction of the distribution.
    """
    n : Optional[Number] = None
    u : Optional[Number] = None
    log_geo : Optional[Number] = None # logarithmic geometric mean
    def __add__(self,other):
        # posterior update
        n1, u1, lp1 = self.n, self.u, self.log_geo
        n2, u2, lp2 = other.n, other.u, other.log_geo
        return PowerConjugate(
            n1 + n2,
            max(u1, u2),
            (n1 * lp1 + n2 * lp2)/(n1+n2))

    def __sub__(self,other):
        # posterior update
        n1, u1, lp1 = self.n, self.u, self.log_geo
        n2, u2, lp2 = other.n, other.u, other.log_geo
        if u1 == u2:
            raise NotImplemented() # it is impossible to deduce the old value
        if u1 < u2:
            raise ValueError() # something is wrong. u2 should be less than u1 if other represents a subset
        return PowerConjugate(
            n1 - n2,
            u1,
            (n1 * lp1 - n2 * lp2)/(n1-n2))

    def sample(self,rng=None):
        B = - self.n * self.log_geo
        a = scipy.stats.gamma(loc=self.n, b=1/B).rvs(random_state=rng)
        u = scipy.stats.pareto(loc=self.u, b=a * self.n).rvs(random_state=rng)
        x = scipy.stats.powerlaw(a, loc=self.l, scale=u).rvs(random_state=rng)
        return x

    def maximum_likelihood_predictive(self):
        a_inv = (np.log(self.u) - self.log_geo)
        a = 1 / max(a_inv, 1e-8) # avoid a_inv == 0
        return scipy.stats.powerlaw(a, scale=self.u)

    def posterior_predictive(self):
        return

    def posterior_predictive_upper_bound(self):
        A = self.n
        B = - self.n * self.log_geo
        return self.u * np.exp(- B * ((self.n/(self.n+1))**(1/A) - 1))

    def posterior_predictive_mean(self):
        A = self.n
        B = - self.n * self.log_geo
        # note: uppergamma : upper incomplete gamma function.
        # Originally tried to use scipy's gammaincc, but it does not support negative arguments.
        return (self.n/(self.n+1)) * self.u * A * (B**A) * np.exp(B) * uppergamma(-A, B*(self.n/(self.n+1))**(1/A))

    @classmethod
    def from_samples(cls, data, a_inv0, self=None):

        # Power(u, a) has a maximum likelihood when
        #
        #   a = 1/ log (u / g).
        #
        #   a = infty <==> log (u / g) = a_inv = 0 <==> sharp distribution.
        #
        # a_inv0 (sufficiently small near 0, but not 0, around 0.2) provides
        # a default sharpness that prevents this. Now consider
        #
        #   log (u/g) = 1/a
        #   log u     = 1/a + log g
        #
        # Thus, to ensure 1/a > 0,
        # we can make the max slightly larger than the geometric mean.
        # There are two ways to achieved this by adjusting the parameters:
        #
        # 1.  u = exp (a_inv0 + log g)
        # 2.  log g = log u - a_inv0
        #

        if len(data) == 0:
            # all data points are below the threshold. such a node should be pruned.
            u = -float("inf")
            log_geo = -float("inf")
        elif len(data) == 1:
            u = max(data)
            log_geo = np.mean(np.log(data))
            # with a single data point, log u - log_geo is surely 0.
            u = np.exp (a_inv0 + log_geo)
        else:
            u = max(data)
            log_geo = np.mean(np.log(data))
            a_inv = np.log(u) - log_geo
            if a_inv == 0:
                # all values are identical, a = infty
                u = np.exp( a_inv0 + log_geo )

        if self is None:
            self = object.__new__(cls)
        self.__init__(n = len(data),
                      u = u,
                      log_geo = log_geo)
        return self
    pass




@dataclass
class TruncatedGaussianConjugate(Distribution):
    """Truncated Gaussian distribution. Bayesian conjugate prior is not defind currently."""
    n    : Optional[Number] = None
    mu   : Optional[Number] = None
    sigma2  : Optional[Number] = None
    u    : Optional[Number] = None
    l    : Optional[Number] = None
    w0   : Optional[Number] = None

    def __add__(self,other):
        # posterior update
        n1, m1, v1, u1, l1, w0 = self.n, self.mu, self.sigma2, self.u, self.l, self.w0
        n2, m2, v2, u2, l2 = other.n, other.mu, other.sigma2, other.u, other.l
        return TruncatedGaussianConjugate(
            n1 + n2,
            (m1 * n1 + m2 * n2) / (n1+n2),
            (v1 * n1 + v2 * n2 + (n1*n2)/(n1+n2)*(m1-m2)**2)/(n1+n2),
            max(u1, u2),
            min(l1, l2),
            w0)

    def __sub__(self,other):
        # posterior update
        n1, m1, v1, u1, l1, w0 = self.n, self.mu, self.sigma2, self.u, self.l, self.w0
        n2, m2, v2, u2, l2 = other.n, other.mu, other.sigma2, other.u, other.l
        if u1 == u2:
            raise NotImplemented() # it is impossible to deduce the old value
        if u1 < u2:
            raise ValueError() # something is wrong. u2 should be less than u1 if other represents a subset
        if l1 == l2:
            raise NotImplemented() # it is impossible to deduce the old value
        if l1 < l2:
            raise ValueError() # something is wrong. u2 should be less than u1 if other represents a subset
        return TruncatedGaussianConjugate(
            n1 - n2,
            (m1 * n1 - m2 * n2) / (n1-n2),
            (v1 * n1 - v2 * n2 - (n1*n2)/(n1-n2)*(m1-m2)**2)/(n1-n2),
            u1, l1, w0)

    def maximum_likelihood_predictive(self):
        # from the documentation:
        #
        # > The parameter loc shifts the mean of the underlying normal
        # > distribution, and scale controls the standard deviation of the
        # > underlying normal, but a and b are still defined with respect to the
        # > standard normal.
        #
        a, b = (self.l - self.mu) / self.sigma2, (self.u - self.mu) / self.sigma2
        return scipy.stats.truncnorm(loc=self.mu, scale=self.sigma2, a=a, b=b)

    def posterior_predictive(self):
        # TODO
        return

    @classmethod
    def from_samples(cls, data, var0, self=None):
        if len(data) == 1:
            var = var0
        else:
            var = np.var(data)
            if var == 0.0:
                var = var0
        u = max(data)
        l = min(data)
        m = (u+l)/2
        if len(data) == 1:
            width = var0
        else:
            width = u-l
            if width == 0.0:
                width = var0
        if self is None:
            self = object.__new__(cls)
        self.__init__(n      = len(data),
                      mu     = np.mean(data),
                      sigma2 = var,
                      u      = m + width/2,
                      l      = m - width/2,
                      w0     = var0)
        return self
    pass



@dataclass
class GeneralizedParetoConjugate(Distribution):
    """
    Generalized Pareto distribution GP(theta, sigma, xi) with a short-tail (xi < 0).
    We model x with a Generalized Pareto with a support x in [l,u].
    Let u=max(x), l=min(x). Then

    x ~ GP(l, (u-l)/a, -1/a) ---  Upper bound = l - sigma/xi = l - (u-l)/a * (-a) = l+u-l = u.

    This is equivalent to a shifted reverted power distribution with a non-0 lower support.

    x-u ~ GP(l-u, (u-l)/a, -1/a)  # support x-u in [l-u, 0]
    x-u ~ GP(-w, w/a, -1/a)       # support x-u in [-w, 0], where w = u-l > 0
    u-x ~ Pow(w, a)               # support u-x in [0, w]

    Due to an unknown lower bound, computation is more expensive.
    Our parameter estimation is derived from the MLE of Power.
    This is similar to Hill's estimator [1] nad location-invariant hill's estimator [2].
    Issue with these estimators are that they tend to be evaluated for xi > 0.

    Bayesian conjugate prior is not defind currently.

    [1] Hill, Bruce M. "A simple general approach to inference about the tail of a distribution." The annals of statistics (1975): 1163-1174.
    [2] Fraga Alves, M. I. "A location invariant Hill-type estimator." Extremes 4.3 (2001): 199-217.
    """
    n : Optional[Number] = None
    u : Optional[Number] = None
    l : Optional[Number] = None
    data : Optional[list] = None # no efficient computation, thus store data directly.
    def __add__(self,other):
        # posterior update
        n1, u1, l1, d1 = self.n, self.u, self.l, self.data
        n2, u2, l2, d2 = other.n, other.u, other.l, other.data
        return GeneralizedParetoConjugate(
            n1 + n2,
            max(u1, u2),
            min(l1, l2),
            d1 + d2,            # list + list : concat
        )

    def __sub__(self,other):
        # posterior update
        n1, u1, l1, d1 = self.n, self.u, self.l, self.data
        n2, u2, l2, d2 = other.n, other.u, other.l, other.data
        if u1 == u2:
            raise NotImplemented() # it is impossible to deduce the old value
        if u1 < u2:
            raise ValueError() # something is wrong. u2 should be less than u1 if other represents a subset
        if l1 == l2:
            raise NotImplemented() # it is impossible to deduce the old value
        if l1 < l2:
            raise ValueError() # something is wrong. u2 should be less than u1 if other represents a subset
        return GeneralizedParetoConjugate(
            n1 - n2,
            u1, l1,
            [ x for x in d1 if not any([ (x is y) for y in d2 ]) ]
        )

    def sample(self,rng=None):
        return

    @cached_property
    def xi(self):
        # hill's estimator
        # xi = np.mean(np.log(self.data/self.l))

        # location invariant hill's estimator (Eq.4) with k0 = 0 (though this is not what is recommended in the paper).
        # Note that we should exclude the minimum value itself from the data.
        #
        # xi = np.mean(np.log((self.data[self.data>self.l] - self.l)/(self.u - self.l)))
        # xi = np.mean(np.log(self.data[self.data>self.l] - self.l)) - np.log(self.u - self.l) # equivalent

        # This is equivalent to the MLE of a of Power. Proof below.
        #
        # Originally for Power(u,a),
        # a_inv = np.log(self.u) - self.log_geo
        # a_inv = np.log(self.u) - np.mean(np.log(self.data))
        # a = 1/ a_inv
        #
        # Since we are using u-x ~ Pow(w, a) and w=u-l, this becomes
        # a_inv = (np.log(self.u-self.l) - np.mean(np.log(self.u-self.data)))
        # a = 1/ a_inv
        #
        # now, since xi = - 1/a = - a_inv,
        data = np.concatenate(self.data)
        xi = np.mean(np.log(self.u-data[data<self.u])) - np.log(self.u-self.l)
        # making sure xi is negative,
        xi = min(xi, -1e-8)
        return xi

    @cached_property
    def sigma(self):
        # sigma can be obtained from the upper bound:
        # u = l - sigma / xi
        # sigma / xi = l - u
        # sigma = xi (l-u)
        return self.xi * (self.l-self.u)

    def maximum_likelihood_predictive(self):
        # note : same as MLE in power distribution which finds a_inv first.
        return scipy.stats.genpareto(self.xi, scale=self.sigma, loc=self.l)

    def posterior_predictive(self):
        return

    @classmethod
    def from_samples(cls, data, w0, self=None):

        if len(data) == 0:
            # all data points are below the threshold. such a node should be pruned.
            u = -float("inf")
            l =  float("inf")
        elif len(data) == 1:
            m = data[0]
            width = w0
            u = m + width/2
            l = m - width/2
        else:
            u = max(data)
            l = min(data)
            width = u-l
            if width == 0.0:
                m = u
                width = w0
                u = m + width/2
                l = m - width/2
        if self is None:
            self = object.__new__(cls)
        self.__init__(n = len(data),
                      u = u,
                      l = l,
                      data = [data])
        return self

    pass



from scipy.sparse import dok_array, coo_array

@dataclass
class NonParametric(Distribution):
    """
    Representation of a non-parameteric distribution, aka histogram.
    The implementation uses sparse arrays that only maintains nonzero entries.
    """
    n : Optional[int] = None
    hist : Optional[coo_array] = None
    u : Optional[int] = None
    def __add__(self,other):
        n1, hist1, u1 = self.n, self.hist, self.u
        n2, hist2, u2 = self.n, other.hist, other.u
        n = n1 + n2
        u = max(u1,u2)
        hist1 = hist1.copy()
        hist1.resize(1,u+1)
        hist2 = hist2.copy()
        hist2.resize(1,u+1)
        hist = hist1 + hist2
        return NonParametric(n, hist, u)

    def __sub__(self,other):
        n1, hist1, u1 = self.n, self.hist, self.u
        n2, hist2, u2 = self.n, other.hist, other.u
        n = n1 + n2
        u = max(u1,u2)
        hist1 = hist1.copy()
        hist1.resize(1,u+1)
        hist2 = hist2.copy()
        hist2.resize(1,u+1)
        hist = hist1 - hist2
        u = hist.argmax(1)[0,0]
        return NonParametric(n, hist, u)

    def maximum_likelihood_predictive(self):
        # note: p may become a zero vector
        return scipy.stats.multinomial(n=1, p=self.pdf)

    @property
    def pdf(self):
        return (self.hist/self.hist.sum()).toarray().flatten()

    @property
    def cdf(self):
        return np.cumsum(self.pdf)

    @property
    def cumulative_histogram(self):
        return np.cumsum(self.hist.toarray().flatten())

    def moment(self, n):
        "Compute the moment of order n. if n=2, this is same as variance."
        hist = dok_array(self.hist)
        return sum([(i ** n) * hist[0,i] for i in hist.nonzero()[1]]) / hist.sum()


    @classmethod
    def from_samples(cls, data, var0, self=None):
        # var0 is ignored.
        if self is None:
            self = object.__new__(cls)

        u = max(max(data),1)
        if u == float("inf"):
            self.__init__(n = len(data), u=u,)
        else:
            hist = dok_array((1,u+1))
            for v in data:
                hist[0,v] += 1
            hist = coo_array(hist)
            self.__init__(n = len(data),
                          hist = hist,
                          u=u,)
        return self


if __name__ == "__main__":
    p = scipy.stats.uniform(loc=2, scale=5)
    print(p, "a", p.a, "b", p.b, "width", p.a-p.b, p.mean(), p.support())
    # works
    assert p.mean() == 4.5
    assert p.support()[0] == 2
    assert p.support()[1] == 2+5
    assert p.support()[1] - p.support()[0] == 5
    # fails
    # assert p.a == 2
    # assert p.b == 2+5
    # assert p.a - p.b == 5

    p = scipy.stats.powerlaw(a=1.2, loc=2, scale=5)
    print(p, "a", p.a, "b", p.b, "width", p.a-p.b, p.mean(), p.support())
    assert p.support()[0] == 2
    assert p.support()[1] == 2+5
    assert p.support()[1] - p.support()[0] == 5
    # fails
    # assert p.a == 2
    # assert p.b == 2+5
    # assert p.a - p.b == 5

    p = scipy.stats.beta(a=100, b=100, loc=2, scale=5)
    print(p, "a", p.a, "b", p.b, "width", p.a-p.b, p.mean(), p.support())
    assert p.mean() == 4.5
    assert p.support()[0] == 2
    assert p.support()[1] == 2+5
    assert p.support()[1] - p.support()[0] == 5
    # fails
    # assert p.a == 2
    # assert p.b == 2+5
    # assert p.a - p.b == 5


