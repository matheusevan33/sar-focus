"""Synthetic checks using analytic echoes and independent reference metrics."""
from __future__ import annotations

import unittest

import numpy as np
from scipy.optimize import brentq

from sar_focus import backproject as BP

C = 299792458.0
RTOL = 3e-5
METRICS = {}


def energy(image,dx,dy):
    return float(np.sum(np.abs(image)**2)*dx*dy)


def profile_metrics(axis,complex_values,first_zero_m):
    """Power FWHM with linear crossings; sidelobes outside fixed known zeros."""
    axis=np.asarray(axis,float);power=np.abs(complex_values)**2
    peak=int(np.argmax(power));normal=power/power[peak]
    left=peak;right=peak
    while left>0 and normal[left]>=.5:left-=1
    while right<len(axis)-1 and normal[right]>=.5:right+=1
    if normal[left]>=.5 or normal[right]>=.5:
        raise ValueError('Half-power crossing is outside the fixed profile support')
    xl=axis[left]+(.5-normal[left])*(axis[left+1]-axis[left])/(normal[left+1]-normal[left])
    xr=axis[right-1]+(.5-normal[right-1])*(axis[right]-axis[right-1])/(normal[right]-normal[right-1])
    main=np.abs(axis-axis[peak])<=first_zero_m
    side=~main
    return {'peak_axis_m':float(axis[peak]),'fwhm_power_m':float(xr-xl),
            'pslr_side_over_main_db':float(10*np.log10(np.max(power[side])/power[peak])),
            'islr_1d_side_over_main_db':float(10*np.log10(np.sum(power[side])/np.sum(power[main]))),
            'first_zero_exclusion_m':float(first_zero_m),'profile_support_m':[float(axis[0]),float(axis[-1])]}


def simulate_point(positions,point,range_axis,fc,bandwidth):
    """Analytic compressed echo; no BP/interpolation code reused from SUT."""
    r=np.sqrt(np.sum((np.asarray(positions,float)-np.asarray(point,float))**2,axis=1))
    envelope=np.sinc((2*bandwidth/C)*(np.asarray(range_axis)[None,:]-r[:,None]))
    return (envelope*np.exp((-4j*np.pi*fc/C)*r[:,None])).astype(np.complex64)


class BackprojectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fc=1.25e9;cls.bandwidth=150e6;cls.start=220.;cls.step=.05
        cls.point=np.array([0.,200.,0.])
        cls.pos=np.column_stack((np.linspace(-25.,25.,129),np.zeros(129),np.full(129,150.)))
        cls.range_axis=cls.start+np.arange(1201)*cls.step
        cls.data=simulate_point(cls.pos,cls.point,cls.range_axis,cls.fc,cls.bandwidth)
        cls.x=np.arange(-120,121)*.05
        cls.y=200.+np.arange(-280,281)*.05
        xx,yy=np.meshgrid(cls.x,cls.y)
        cls.grid=np.column_stack((xx.ravel(),yy.ravel(),np.zeros(xx.size)))
        cls.result=BP(cls.data,cls.pos,cls.grid,cls.start,cls.step,cls.fc,chunk_pixels=1024)
        cls.image=np.asarray(cls.result['complex_image']).reshape(len(cls.y),len(cls.x))
        cls.center=(len(cls.y)//2,len(cls.x)//2)
        cls.small_grid=cls.grid[::997].copy()

    def compare_complex(self,a,b,rtol=RTOL):
        a=np.asarray(a);b=np.asarray(b)
        residual=np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30)
        self.assertLessEqual(residual,rtol)
        return float(residual)

    def small(self,data=None,positions=None,targets=None,**kwargs):
        return BP(self.data if data is None else data,self.pos if positions is None else positions,
                  self.small_grid if targets is None else targets,self.start,self.step,self.fc,**kwargs)

    def test_01_psf_point_known_trajectory(self):
        p=np.abs(self.image)**2;row,col=np.unravel_index(np.argmax(p),p.shape)
        error=float(np.hypot(self.x[col],self.y[row]-200.))
        self.assertLessEqual(error,np.sqrt(2)*.05+1e-8)
        first_az=(C/self.fc)*250./(2*50.)
        first_rg=C/(2*self.bandwidth*.8)
        az=profile_metrics(self.x,self.image[self.center[0]],first_az)
        rg=profile_metrics(self.y-200.,self.image[:,self.center[1]],first_rg)
        for met,null in [(az,first_az),(rg,first_rg)]:
            expected=.8859*null;met['small_aperture_expected_fwhm_m']=expected
            met['fwhm_ratio_to_approximation']=met['fwhm_power_m']/expected
            self.assertGreaterEqual(met['fwhm_ratio_to_approximation'],.8)
            self.assertLessEqual(met['fwhm_ratio_to_approximation'],1.2)
            self.assertLess(met['pslr_side_over_main_db'],-9.)
            self.assertLess(met['islr_1d_side_over_main_db'],-6.)
        xx,yy=np.meshgrid(self.x,self.y-200.)
        main=(np.abs(xx)<=first_az)&(np.abs(yy)<=first_rg)
        METRICS['point_spread_function']={'synthetic_only':True,'peak_error_m':error,'azimuth':az,'ground_range':rg,
            'islr_2d_fixed_rectangle_db':float(10*np.log10(p[~main].sum()/p[main].sum())),
            'energy_on_fixed_grid':energy(self.image,.05,.05),
            'center_complex_amplitude':float(abs(self.image[self.center])),
            'ideal_unweighted_peak_amplitude':129,
            'center_coherence_factor':float(np.asarray(self.result['coherence_factor']).reshape(p.shape)[self.center])}
        self.assertGreater(abs(self.image[self.center]),.95*129)
        self.assertGreater(METRICS['point_spread_function']['center_coherence_factor'],.98)

    def test_02_complex_phase_opposition_cancels(self):
        positions=np.zeros((2,3));target=np.array([[10.,0.,0.]])
        data=np.zeros((2,21),np.complex64);data[:,10]=np.array([1.,-1.])*np.exp(-4j*np.pi*self.fc*10/C)
        result=BP(data,positions,target,0.,1.,self.fc)
        self.assertLess(abs(result['complex_image'][0]),1e-6)
        self.assertLess(result['coherence_factor'][0],1e-12)
        self.assertGreater(result['incoherent_power'][0],0.)
        self.assertEqual(int(result['counts'][0]),2)
        METRICS['phase_opposition']={'complex_amplitude':float(abs(result['complex_image'][0])),
             'coherence_factor':float(result['coherence_factor'][0]),'incoherent_power':float(result['incoherent_power'][0])}

    def test_03_complex_linearity_and_energy_scaling(self):
        a=self.small();factor=2*np.exp(.7j);b=self.small(data=(factor*self.data).astype(np.complex64))
        err=self.compare_complex(b['complex_image'],factor*a['complex_image'])
        ratio=energy(b['complex_image'],1.,1.)/energy(a['complex_image'],1.,1.)
        self.assertAlmostEqual(ratio,4.,delta=5e-4)
        d2=np.roll(self.data,3,axis=1)*(.35-.17j)
        r2=self.small(data=d2);r12=self.small(data=self.data+d2)
        errsum=self.compare_complex(r12['complex_image'],a['complex_image']+r2['complex_image'])
        METRICS['linearity']={'complex_scalar_relative_error':err,'sum_relative_error':errsum,'energy_gain_for_2x_amplitude':ratio}

    def test_04_chunks_pulse_order_and_aperture_partitions(self):
        base=self.small(chunk_pixels=1)
        bigger=self.small(chunk_pixels=73)
        chunkerr=self.compare_complex(bigger['complex_image'],base['complex_image'])
        rng=np.random.default_rng(529);order=rng.permutation(len(self.pos))
        weights=np.linspace(.5,1.5,len(self.pos));phase=.3*np.sin(np.arange(len(self.pos)))
        weighted=self.small(weights=weights,pulse_phase=phase)
        perm=self.small(data=self.data[order],positions=self.pos[order],weights=weights[order],pulse_phase=phase[order])
        ordererr=self.compare_complex(perm['complex_image'],weighted['complex_image'])
        groups=np.arange(len(self.pos))%3
        grouped=self.small(groups=groups)
        subs=np.asarray(grouped['subaperture_complex'])
        self.assertEqual(subs.shape,(3,len(self.small_grid)))
        grouperr=self.compare_complex(subs.sum(axis=0),base['complex_image'])
        aa=self.small(data=self.data[:61],positions=self.pos[:61])
        bb=self.small(data=self.data[61:],positions=self.pos[61:])
        spliterr=self.compare_complex(aa['complex_image']+bb['complex_image'],base['complex_image'])
        METRICS['partition_invariances']={'chunk_relative_error':chunkerr,'permuted_pulses_relative_error':ordererr,
             'group_sum_relative_error':grouperr,'separate_aperture_sum_relative_error':spliterr}

    def test_05_ecef_translation_and_range_crop(self):
        base=self.small();offset=np.array([5500000.,-1200000.,3200000.])
        translated=self.small(positions=self.pos+offset,targets=self.small_grid+offset)
        trerr=self.compare_complex(translated['complex_image'],base['complex_image'])
        k=100
        cropped=BP(self.data[:,k:],self.pos,self.small_grid,self.start+k*self.step,self.step,self.fc)
        crop_error=self.compare_complex(cropped['complex_image'],base['complex_image'])
        METRICS['coordinates_and_delay']={'ecef_translation_relative_error':trerr,'removed_bins':k,'range_crop_relative_error':crop_error}

    def test_06_phase_sign_and_explicit_pulse_correction(self):
        correct=self.small(targets=self.point[None,:])
        wrong=self.small(targets=self.point[None,:],phase_sign=-1)
        ratio=float(abs(wrong['complex_image'][0]/correct['complex_image'][0])**2)
        self.assertLess(ratio,.2)
        rng=np.random.default_rng(614);error=rng.uniform(-np.pi,np.pi,len(self.pos))
        corrupt=(self.data*np.exp(1j*error[:,None])).astype(np.complex64)
        repaired=self.small(data=corrupt,targets=self.point[None,:],pulse_phase=-error)
        err=self.compare_complex(repaired['complex_image'],correct['complex_image'])
        METRICS['phase_convention']={'wrong_sign_center_power_fraction':ratio,'known_pulse_phase_correction_relative_error':err}

    def test_07_exact_bins_boundaries_and_complex_weights(self):
        phase=np.exp(-4j*np.pi*self.fc*10/C)
        data=np.zeros((2,11),np.complex64);data[:,10]=(2+3j)*phase
        positions=np.zeros((2,3));target=np.array([[10.,0.,0.]])
        res=BP(data,positions,target,0.,1.,self.fc,weights=np.array([1.,3.]))
        self.compare_complex(res['complex_image'],np.array([4*(2+3j)]))
        self.assertAlmostEqual(float(res['weight_sum'][0]),4.,delta=1e-7)
        self.assertEqual(int(res['counts'][0]),2)
        self.assertAlmostEqual(float(res['coherence_factor'][0]),1.,delta=1e-6)
        targets=np.array([[.5,0.,0.],[100.,0.,0.]])
        empty=BP(data,positions,targets,1.,1.,self.fc)
        self.assertTrue(np.all(np.asarray(empty['counts'])==0))
        self.assertTrue(np.all(np.asarray(empty['weight_sum'])==0))
        vals=np.asarray(empty['complex_image'])
        self.assertTrue(np.all((np.abs(vals)==0)|~np.isfinite(vals)))

    def test_08_invalid_inputs_are_rejected(self):
        for kwargs in [{'range_step_m':0.},{'range_step_m':-1.},{'frequency_hz':0.},
                       {'weights':np.full(len(self.pos),-1.)},{'phase_sign':0},
                       {'data':self.data.real},{'antenna_xyz':self.pos[:-1]},
                       {'antenna_xyz':np.full_like(self.pos,np.nan)}]:
            defaults={'data':self.data,'antenna_xyz':self.pos,'targets_xyz':self.point[None,:],
                      'range_start_m':self.start,'range_step_m':self.step,'frequency_hz':self.fc}
            defaults.update(kwargs)
            with self.subTest(parameters=list(kwargs)):
                with self.assertRaises((ValueError,TypeError)):
                    BP(**defaults)
        # Declared API masks invalid DEM targets, but rejects invalid navigation.
        invalid=self.small(targets=np.array([[np.nan,0.,0.],[0.,np.inf,0.]]))
        self.assertTrue(np.all(np.asarray(invalid['counts'])==0))
        self.assertTrue(np.all(np.asarray(invalid['complex_image'])==0))
        self.assertTrue(np.all(np.asarray(invalid['coherence_factor'])==0))
        nan_data=self.data.copy();nan_data[:]=np.nan+1j*np.nan
        try:
            result=self.small(data=nan_data,targets=self.point[None,:])
        except (ValueError,TypeError):
            METRICS['all_nan_data_handling']='explicit rejection'
        else:
            self.assertTrue(np.all(np.asarray(result['counts'])==0))
            vals=np.asarray(result['complex_image'])
            self.assertTrue(np.all((np.abs(vals)==0)|~np.isfinite(vals)))
            METRICS['all_nan_data_handling']='excluded contributions, zero count'

    def test_09_refraction_n1_and_vertical_optical_distance(self):
        base=self.small(targets=self.point[None,:])
        no_index=self.small(targets=self.point[None,:],surface_z=2.,refractive_index=1.)
        self.compare_complex(no_index['complex_image'],base['complex_image'])
        data=np.zeros((1,21),np.complex64);data[0,14]=np.exp(-4j*np.pi*self.fc*14/C)
        position=np.array([[0.,0.,10.]]);target=np.array([[0.,0.,-2.]])
        bent=BP(data,position,target,0.,1.,self.fc,surface_z=0.,refractive_index=2.)
        vacuum=BP(data,position,target,0.,1.,self.fc,refractive_index=1.)
        self.compare_complex(bent['complex_image'],np.ones(1,dtype=complex))
        self.assertLess(abs(vacuum['complex_image'][0]),1e-7)
        METRICS['vertical_refraction']={'one_way_geometric_m':12,'one_way_optical_m':14,'focused_complex_amplitude':float(abs(bent['complex_image'][0]))}

    def test_10_metric_definition_uses_power_and_fixed_support(self):
        axis=np.arange(-2000,2001)*.0025;sigma=.8
        amp=np.exp(-.5*(axis/sigma)**2).astype(complex)
        met=profile_metrics(axis,amp,2.0)
        self.assertAlmostEqual(met['fwhm_power_m'],2*np.sqrt(np.log(2))*sigma,delta=.003)
        sinc=np.sinc(axis).astype(complex);met=profile_metrics(axis,sinc,1.)
        self.assertAlmostEqual(met['fwhm_power_m'],.88589294,delta=.003)
        self.assertAlmostEqual(met['pslr_side_over_main_db'],-13.26146,delta=.05)
        METRICS['metric_self_check']={'sinc_power_fwhm':met['fwhm_power_m'],'sinc_pslr_db':met['pslr_side_over_main_db']}

    def test_11_off_grid_target_and_nonzero_dem_height(self):
        point=np.array([.137,200.083,-1.37])
        data=simulate_point(self.pos,point,self.range_axis,self.fc,self.bandwidth)
        x=np.arange(-20,21)*.05;y=200.+np.arange(-25,26)*.05
        xx,yy=np.meshgrid(x,y);grid=np.column_stack((xx.ravel(),yy.ravel(),np.full(xx.size,point[2])))
        result=self.small(data=data,targets=grid)
        p=np.abs(result['complex_image'])**2;peak=int(np.argmax(p));error=float(np.linalg.norm(grid[peak]-point))
        self.assertLessEqual(error,np.sqrt(2)*.05)
        METRICS['off_grid_nonzero_dem']={'true_target_m':point.tolist(),'peak_target_m':grid[peak].tolist(),'error_m':error}

    def test_12_oblique_refraction_against_independent_snell_root(self):
        # Independent scalar root of Snell's law; no SUT optical_path is called.
        horizontal=8.;height=12.;depth=3.;n=1.8
        def snell(x):
            return n*x/np.hypot(depth,x)-(horizontal-x)/np.hypot(height,horizontal-x)
        leg=brentq(snell,0.,horizontal,xtol=1e-13)
        optical=float(np.hypot(height,horizontal-leg)+n*np.hypot(depth,leg))
        axis=np.arange(7001)*.005
        profile=(np.sinc((axis-optical)/.5)*np.exp(-4j*np.pi*self.fc*optical/C)).astype(np.complex64)[None,:]
        result=BP(profile,np.array([[0.,0.,height]]),np.array([[horizontal,0.,-depth]]),0.,.005,self.fc,
                  surface_z=0.,refractive_index=n)
        self.assertLess(abs(result['complex_image'][0]-1),3e-4)
        METRICS['oblique_refraction']={'independent_optical_path_m':optical,'snell_residual':float(snell(leg)),
                                      'focused_complex_error':float(abs(result['complex_image'][0]-1))}


if __name__ == "__main__":
    unittest.main()
