# code: utf-8
# author: Xudong Zheng
# email: z786909151@163.com

"""Transfer functions and soil-layer resampling utilities for VIC parameters."""


import numpy as np

class TF_VIC:
    """Transfer-function collection for VIC parameter derivation."""

    def __init__(self) -> None:
        pass

    @staticmethod
    def b_infilt(elev_std, g1, g2):
        """Calculate VIC infiltration parameter ``b_infilt``.

        Parameters
        ----------
        elev_std : ndarray
            Elevation standard-deviation values.
        g1 : float
            Calibration coefficient.
        g2 : float
            Calibration coefficient.

        Returns
        -------
        ndarray
            ``b_infilt`` values clipped to valid range.
        """
        # Dumenil, L. and Todini, E.: A rainfall-runoff scheme for use in the Hamburg climate model, Advances in theoretical hydrology, 129-157, 1992.
        # Hurk, B. and Viterbo, P.: The Torne-Kalix PILPS 2(e) experiment as a test bed for modifications to the ECMWF land surface scheme, Global Planet Change, 38, 165-173, 10.1016/S0921-8181(03)00027-4, 2003.
        # b_infilt, N/A, 0.01~0.5 = log(elev_std) - elev_std_min / log(elev_std) + elev_std_max
        # g1, g2: 0.0 (-2.0, 1.0), 1.0 (0.8, 1.2)
        # Arithmetic mean
        b_infilt_min = 0.001
        b_infilt_max = 0.50
        ret = (np.log(elev_std) - g1) / (np.log(elev_std) + g2 * 10)

        ret[ret > b_infilt_max] = b_infilt_max
        ret[ret < b_infilt_min] = b_infilt_min
        return ret

    @staticmethod
    def total_depth(total_depth_original, g):
        """Scale total soil depth.

        Parameters
        ----------
        total_depth_original : ndarray
            Original total depth values.
        g : float
            Multiplicative scaling factor.

        Returns
        -------
        ndarray
            Scaled total depth values.
        """
        # total_depth, m
        # g: 1.0 (0.1, 4.0)
        # Arithmetic mean
        ret = total_depth_original * g
        return ret

    @staticmethod
    def depth(total_depth, soillayerresampler, g):
        """Distribute total depth into VIC layers using breakpoints.

        Parameters
        ----------
        total_depth : ndarray
            Total soil depth.
        soillayerresampler : SoilLayerResampler
            Layer resampler instance used to create grouping.
        g : sequence of int
            Breakpoint indices, for example ``[2, 6]``.

        Returns
        -------
        list of ndarray
            Depth values of each aggregated layer.

        Notes
        -----
        ``g`` is treated as breakpoint indices of original layers.
        For example, with 11 source layers and ``g=[2, 6]``, grouped layers are:
        ``[0,1]``, ``[2,3,4,5]``, and ``[6,7,8,9,10]``.

        Examples
        --------
        >>> resampler = SoilLayerResampler([10,10,10,20,20,30,30,40,50,50,50])
        >>> TF_VIC.depth(np.array([320.0]), resampler, [2, 6])
        [array([20.]), array([80.]), array([220.])]
        """
        # total_depth, m
        # depth, m
        # g: 
        # g1, g2: num1 (1, 3), num2 (3, 8), int
        # set num1 as the num of end CONUS layer num of the first layer
        # set num2 as the num of end CONUS layer num of the second layer
        # d1 0~0.15, d2 0.2~0.5, d3 0.7~1.5, d2 > d1, default d1 (0.1), d2 (0.5), d3 (3.0)
        # Arithmetic mean
        
        # resampler
        soillayerresampler.create_grouping(g)
        grouping = soillayerresampler.grouping
        
        # transfer into percent
        depth_percentages = grouping['depth_percentages']
        
        # transfer g1, g2 into percentile
        ret = [total_depth * p for p in depth_percentages]
        
        return ret

    @staticmethod
    def ksat(sand, clay, g1, g2, g3):
        """
        Calculate the saturated hydraulic conductivity (Ks) using the formula from Cosby et al. (1984).

        Parameters
        ----------
        sand : float
            The percentage of sand in the soil.
        clay : float
            The percentage of clay in the soil.
        g1 : float
            The constant parameter for the model.
        g2 : float
            The constant parameter for the model.
        g3 : float
            The constant parameter for the model.

        Returns
        -------
        float
            The saturated hydraulic conductivity in mm/s.
        """
        # Cosby et al. WRR 1984, log Ks = 0.0126x1 (- 0.0064x3) -0.6
        # sand/clay: %
        # inches/hour -> 25.4 -> mm/hour -> /3600 -> mm/s
        # g1, g2, g3: -0.6 (-0.66, -0.54), 0.0126 (0.0113, 0.0139), -0.0064 (-0.0070, -0.0058)
        # Harmonic mean
        unit_factor1 = 25.4
        unit_factor2 = 1 / 3600
        ret = (10 ** (g1 + g2 * sand + g3 * clay)) * unit_factor1 * unit_factor2
        return ret

    # def ksat(sand, silt, g1, g2, g3):
    #     # campbell & shiozawa 1994
    #     # factor_unit
    #     clay = 100 - sand - silt
    #     ret = g1 * np.exp(g2 * sand + g3 * clay)
    #     return ret

    @staticmethod
    def phi_s(sand, clay, g1, g2, g3):
        """
        Calculate the saturated water content (phi_s) or porosity using the formula from Cosby et al. (1984).

        Parameters
        ----------
        sand : float
            The percentage of sand in the soil.
        clay : float
            The percentage of clay in the soil.
        g1 : float
            The constant parameter for the model.
        g2 : float
            The constant parameter for the model.
        g3 : float
            The constant parameter for the model.

        Returns
        -------
        float
            The saturated water content in m3/m3 (or mm/mm).
        """
        # Cosby et al. WRR 1984, Qs (φs) = -0.142x1 (- 0.037x3) + 50.5
        # Qs, saturated water content, namely, the porosity, namely the phi_s, m3/m3 or mm/mm
        # g1, g2, g3: 50.05 (45.5, 55.5), -0.142 (-0.3, -0.01), -0.037 (-0.1, -0.01)
        # Arithmetic mean
        ret = (g1 + g2 * sand + g3 * clay) / 100

        return ret

    # def phi_s(sand, silt, bd_in, g1, g2, g3):
    #     # Zacharias & Wessolek 2007
    #     clay = 100 - sand - silt
    #     if sand < 66.5:
    #         ret = g1 + g2 * clay + g3 * bd_in / 1000
    #     else:
    #         ret = g1 + g2 * clay + g3 * bd_in / 1000
    #     return ret

    # def phi_s(phi_s):
    #     # read from file
    #     phi_s_min = 0.0
    #     phi_s_max = 1.0

    #     ret = phi_s
    #     ret = ret / 100.0

    #     ret = ret if ret < phi_s_max else phi_s_max
    #     ret = ret if ret > phi_s_min else phi_s_min
    #     return ret

    @staticmethod
    def psis(sand, silt, g1, g2, g3):
        """
        Calculate the saturation matric potential (psis) using the formula from Cosby et al. (1984).

        Parameters
        ----------
        sand : float
            The percentage of sand in the soil.
        silt : float
            The percentage of silt in the soil.
        g1 : float
            The constant parameter for the model.
        g2 : float
            The constant parameter for the model.
        g3 : float
            The constant parameter for the model.

        Returns
        -------
        float
            The saturation matric potential in kPa.
        """
        # saturation matric potential, ψs, Cosby et al. WRR 1984, logψs = -0.0095x1 (+ 0.0063x2) + 1.54
        # kPa/cm-H2O
        # g1, g2, g3: 1.54 (1.0, 2.0), -0.0095 (-0.01, -0.009), 0.0063 (0.006, 0.0066)
        # Arithmetic mean
        ret = g1 + g2 * sand + g3 * silt
        unit_factor1 = 0.0980665  # 0.0980665 kPa/cm-H2O. Cosby give psi_sat in cm of water (cm-H2O), 1cm H₂O=0.0980665 kPa
        ret = -1 * (10 ** (ret)) * unit_factor1
        return ret

    @staticmethod
    def b_retcurve(sand, clay, g1, g2, g3):
        """
        Calculate the slope of the retention curve (b) using the formula from Cosby et al. (1984).

        Parameters
        ----------
        sand : float
            The percentage of sand in the soil.
        clay : float
            The percentage of clay in the soil.
        g1 : float
            The constant parameter for the model.
        g2 : float
            The constant parameter for the model.
        g3 : float
            The constant parameter for the model.

        Returns
        -------
        float
            The slope of the retention curve.
        """
        # b (slope of cambell retention curve in log space), N/A, ψ = ψc(θ/θs)-b
        # Cosby et al. WRR 1984, b = 0.157x3 (- 0.003x1) + 3.10, b~=0~20
        # g1, g2, g3: 3.1 (2.5, 3.6), 0.157 (0.1, 0.2), -0.003 (-0.005, -0.001)
        # Arithmetic mean
        ret = g1 + g2 * clay + g3 * sand
        return ret

    @staticmethod
    def expt(b_retcurve, g1, g2):
        """
        Calculate the exponent in Campbell's equation for hydraulic conductivity. (Brooks-Corey relationship)

        Parameters
        ----------
        b_retcurve : float
            The slope of the retention curve.
        g1 : float
            The constant parameter for the model.
        g2 : float
            The constant parameter for the model.

        Returns
        -------
        float
            The exponent in Campbell's equation for hydraulic conductivity (k = ks (θ/θs)^(2b+3)).
        """
        # the exponent in Campbell's equation for hydraulic conductivity, k = ks (θ/θs)2b+3
        # expt = 2b+3 should be > 3
        # g1, g2: 3.0 (2.8, 3.2), 2.0 (1.5, 2.5)
        # Arithmetic mean
        ret = g1 + g2 * b_retcurve
        return ret

    @staticmethod
    def fc(phi_s, b_retcurve, psis, sand, g):
        """
        Calculate the field capacity (fc) using Campbell's equation for hydraulic conductivity.

        Parameters
        ----------
        phi_s : float
            The saturated water content (porosity).
        b_retcurve : float
            The slope of the retention curve (b).
        psis : float
            The saturation matric potential (ψs).
        sand : float
            The percentage of sand in the soil.
        g : float
            The constant parameter for the model.

        Returns
        -------
        float
            The field capacity (θ) in m³/m³ or %.
        """
        # campbell 1974, ψ = ψc(θ/θs)^-b, saturation condition
        # ψ = ψc(θ/θs)^-b -> ψ/ψc = (θ/θs)^-b -> θ/θs = (ψ/ψc)^(-1/b) -> θ = θs * ψ/ψc^(-1/b)
        # m3/m3 or %
        # g: 1.0 (0.8, 1.2)
        # Arithmetic mean
        psi_fc = np.full_like(phi_s, fill_value=-10)  # ψfc kPa/cm-H2O, -30~-10kPa
        psi_fc[sand < 70] = -20
        psi_fc[sand < 50] = -33

        # psi_fc = np.full_like(phi_s, fill_value=-10)  # ψfc kPa/cm-H2O, -30~-10kPa or -33kPa？
        # psi_fc[sand <= 69] = -20

        ret = g * phi_s * (psi_fc / psis) ** (-1 / b_retcurve)
        return ret

    @staticmethod
    def d1(Ks, slope_mean, phi_s, depth, g):
        """
        Calculate the d1 parameter, with units of day^-1, the coefficient of the linear reservoir (baseflow, bottom layer).
        Darcy law.
        Mizukami, N., Clark, M., Newman, A., Wood, A., Gutmann, E., Nijssen, B., Rakovec, O., and Samaniego, L.: Toward seamless large domain parameter estimation for hydrologic models, Water Resources Research, 53, 10.1002/2017wr020401, 2017.

        Parameters
        ----------
        Ks : float
            Hydraulic conductivity at layer 3 (m/s).
        slope_mean : float
            Mean slope value.
        g : float
            Constant parameter for the model (2.0 (1.75, 3.5)).

        Returns
        -------
        float
            The d1 value in day^-1, bounded between a minimum and maximum range.
        """
        # Ks: layer3
        # d1, [day^-1]
        # Harmonic mean
        d1_min = 0.0001
        d1_max = 1.0
        unit_factor1 = 60 * 60 * 24
        unit_factor2 = 0.01
        Sf = 1.0  # Sf is a normalization factor of soil moisture [L] set to one
        ret = (Ks * unit_factor1) * (slope_mean * unit_factor2) / (10**g) / Sf

        ret[ret > d1_max] = d1_max
        ret[ret < d1_min] = d1_min
        return ret

    @staticmethod
    def d2(Ks, slope_mean, d4, g):
        """
        Calculate the d2 parameter with units of day^-d4, the coefficient of the nonlinear reservoir (baseflow, bottom layer).
        Darcy law.
        Mizukami, N., Clark, M., Newman, A., Wood, A., Gutmann, E., Nijssen, B., Rakovec, O., and Samaniego, L.: Toward seamless large domain parameter estimation for hydrologic models, Water Resources Research, 53, 10.1002/2017wr020401, 2017.

        Parameters
        ----------
        Ks : float
            Hydraulic conductivity at layer 3 (m/s).
        slope_mean : float
            Mean slope value.
        d4 : float
            Exponent for d4.
        g : float
            Constant parameter for the model (2.0 (1.75, 3.5)).

        Returns
        -------
        float
            The d2 value, bounded between a minimum and maximum range.
        """
        # Ks: layer3
        # d2, [day^-d4]
        # Harmonic mean
        d2_min = 0.0001
        d2_max = 1.0
        unit_factor1 = 60 * 60 * 24
        unit_factor2 = 0.01
        Sf = 1.0  # Sf is a normalization factor of soil moisture [L] set to one
        ret = (Ks * unit_factor1) * (slope_mean * unit_factor2) / (10**g) / (Sf**d4)

        ret[ret > d2_max] = d2_max
        ret[ret < d2_min] = d2_min

        return ret

    @staticmethod
    def d3(fc, phi_s, depth, g):
        """
        Calculate the d3 parameter in mm, the soil mois-ture level at which the baseflow transitions from linear to nonlinear.
        Darcy law.
        Mizukami, N., Clark, M., Newman, A., Wood, A., Gutmann, E., Nijssen, B., Rakovec, O., and Samaniego, L.: Toward seamless large domain parameter estimation for hydrologic models, Water Resources Research, 53, 10.1002/2017wr020401, 2017.

        Parameters
        ----------
        fc : float
            Field capacity (m³/m³).
        depth : float
            Depth of the soil layer (m).
        g : float
            Constant parameter for the model (1.0 (0.001, 2.0)).

        Returns
        -------
        float
            The d3 value in mm, bounded between a minimum and maximum range.
        """
        # depth: layer3, m
        # d3, [mm]
        # Arithmetic mean
        unit_factor1 = 1000
        depth_mm = depth * unit_factor1

        d3_min = 0.0001
        d3_max = phi_s * 0.8 * depth_mm  # <= 80% phi_s * depth_mm

        ret = fc * depth_mm * g
        ret = np.minimum(ret, d3_max)
        ret = np.maximum(ret, d3_min)
        
        return ret

    @staticmethod
    def d4(g=2):  # set to 2
        """
        Return the value for d4, typically set to 2, the exponent of the nonlinear part of the outflow curve (note that d4>=1).

        Parameters
        ----------
        g : float, optional
            Constant parameter for the model (default is 2.0 (1.2, 2.5)).

        Returns
        -------
        float
            The value of d4.
        """
        # g: 2.0 (1.2, 2.5)
        # Arithmetic mean
        ret = g
        return ret

    @staticmethod
    def cexpt(d4):  # set to d4
        """
        Return the value for cexpt, which is equal to d4.

        Parameters
        ----------
        d4 : float
            Exponent value for the d4 parameter.

        Returns
        -------
        float
            The value of cexpt.
        """
        # cexpt is c
        # Arithmetic mean
        ret = d4
        return ret

    @staticmethod
    def Dsmax(d1, d2, d3, cexpt, phi_s, depth):
        """
        Calculate the maximum soil moisture (Dsmax).

        Parameters
        ----------
        d1 : float
            The d1 parameter value.
        d2 : float
            The d2 parameter value.
        d3 : float
            The d3 parameter value.
        cexpt : float
            The cexpt parameter value, typically equal to d4.
        phi_s : float
            The saturated soil water content (m³/m³).
        depth : float
            Depth of the soil layer (m).

        Returns
        -------
        float
            The maximum soil moisture (Dsmax) in mm or mm/day.
        """
        # ceta_s (maximum soil moisture, mm) = phi_s * (depth * unit_factor1), phi_s (Saturated soil water content, m3/m3)
        # Dsmax, mm or mm/day, 0.1~30.0, 10 is a common value
        # layer3
        # Harmonic mean
        Dsmax_min = 0.1
        Dsmax_max = 30.0
        unit_factor1 = 1000
        ret = d2 + d1 * (phi_s * (depth * unit_factor1))
        # ret = d2 * (phi_s * (depth * unit_factor1) - d3) ** cexpt + d1*(phi_s * (depth * unit_factor1))

        ret[ret > Dsmax_max] = Dsmax_max
        ret[ret < Dsmax_min] = Dsmax_min
        return ret

    @staticmethod
    def Ds(d1, d3, Dsmax):
        """
        Calculate the Ds parameter, typically used as a fraction.

        Parameters
        ----------
        d1 : float
            The d1 parameter value.
        d3 : float
            The d3 parameter value.
        Dsmax : float
            The maximum soil moisture (Dsmax).

        Returns
        -------
        float
            The Ds value, bounded between a minimum and maximum range.
        """
        # [day^-d4] or fraction, 0.0001~1, 0.02 is a common value
        # Harmonic mean
        Ds_min = 0.0001
        Ds_max = 1.0
        ret = d1 * d3 / Dsmax

        ret[ret > Ds_max] = Ds_max
        ret[ret < Ds_min] = Ds_min
        return ret

    @staticmethod
    def Ws(d3, phi_s, depth):
        """
        Calculate the fraction of water available in the soil (Ws).

        Parameters
        ----------
        d3 : float
            The d3 parameter value (mm).
        phi_s : float
            The saturated soil water content (m³/m³).
        depth : float
            The depth of the soil layer (m).

        Returns
        -------
        float
            The fraction of available water in the soil (Ws), bounded between a minimum and maximum range.
        """
        # fraction, 0.0001~1, 0.8 is a common value
        # Arithmetic mean
        Ws_min = 0.0001
        Ws_max = 1.0
        unit_factor1 = 1000
        ret = d3 / (phi_s * depth * unit_factor1)

        ret[ret > Ws_max] = Ws_max
        ret[ret < Ws_min] = Ws_min
        # ret = ret if ret < Ws_max else Ws_max
        # ret = ret if ret > Ws_min else Ws_min
        return ret

    # def Ds():
    #     pass

    # def Dsmax(Ks, slope, beta):
    #     return Ks * slope / (10 ** beta)

    # def Ws(Wf, Wm, beta):
    #     return Wf / Wm * beta

    @staticmethod
    def init_moist(phi_s, depth):
        """
        Initialize the soil moisture (init_moist) in mm.

        Parameters
        ----------
        phi_s : float
            The saturated soil water content (m³/m³).
        depth : float
            The depth of the soil layer (m).

        Returns
        -------
        float
            The initialized soil moisture in mm.
        """
        # init_moist, mm
        # Arithmetic mean
        unit_factor1 = 1000.0
        ret = phi_s * (depth * unit_factor1)
        return ret

    @staticmethod
    def dp(g):
        """
        Calculate the dp parameter based on the given constant (g).

        Parameters
        ----------
        g : float
            A constant parameter for the model (typically 1.0 (0.9, 1.1)).

        Returns
        -------
        float
            The dp value.
        """
        # 1.0 (0.9, 1.1)
        # Arithmetic mean
        ret = 4.0 * g
        return ret

    @staticmethod
    def bubble(expt, g1, g2):
        """
        Calculate the bubble parameter based on Schaperow et al. (2021).

        Parameters
        ----------
        expt : float
            The exponent in Campbell's equation.
        g1 : float
            Constant parameter for the model (typically 0.32 (0.1, 0.8)).
        g2 : float
            Constant parameter for the model (typically 4.3 (0.0, 10.0)).

        Returns
        -------
        float
            The bubble parameter value.
        """
        # Schaperow, J., Li, D., Margulis, S., and Lettenmaier, D.: A near-global, high resolution land surface parameter dataset for the variable infiltration capacity model, Scientific Data, 8, 216, 10.1038/s41597-021-00999-4, 2021.
        # g1, g2: 0.32 (0.1, 0.8), 4.3 (0.0, 10.0)
        # Arithmetic mean
        ret = g1 * expt + g2
        return ret

    @staticmethod
    def quartz(sand, g):
        """
        Calculate the quartz content in the soil based on sand content and g.

        Parameters
        ----------
        sand : float
            The sand content in the soil (%).
        g : float
            Constant parameter for the model (typically 0.8 (0.7, 0.9)).

        Returns
        -------
        float
            The quartz content, bounded between a minimum and maximum range.
        """
        # g: 0.8 (0.7, 0.9)
        # Arithmetic mean
        quartz_min = 0.0
        quartz_max = 1.0
        unit_factor1 = 100

        ret = sand * g / unit_factor1

        ret[ret > quartz_max] = quartz_max
        ret[ret < quartz_min] = quartz_min
        # ret = ret if ret < quartz_max else quartz_max
        # ret = ret if ret > quartz_min else quartz_min
        return ret

    @staticmethod
    def bulk_density(bulk_density, g):
        """
        Calculate the bulk density of the soil based on the given value and g.

        Parameters
        ----------
        bulk_density : float
            The bulk density of the soil (kg/m³), read from file.
        g : float
            Constant parameter for the model (typically 1.0 (0.9, 1.1)).

        Returns
        -------
        float
            The bulk density value, bounded between a minimum and maximum range.
        """
        # read from file
        # g: 1.0 (0.9, 1.1)
        # Arithmetic mean
        bd_min = 805.0
        bd_max = 1880.0

        ret = bulk_density * g

        ret[ret > bd_max] = bd_max
        ret[ret < bd_min] = bd_min

        # bd_slope = (bd_temp - bd_min) / (bd_max - bd_min)
        # bd_slope[bd_slope > 1.0] = 1.0
        # bd_slope[bd_slope < 0.0] = 0.0
        # ret = bd_slope * (bd_max - bd_min) + bd_min

        return ret

    # def bulk_density(bd_in, g):
    #     bd_min = 805.0
    #     bd_max = 1880.0
    #     bd_temp = g * bd_in
    #     bdslope = (bd_temp - bd_min) / (bd_max - bd_min)

    #     ret = bdslope * (bd_max - bd_min) + bd_min
    #     return ret

    @staticmethod
    def soil_density(g):
        """
        Calculate the soil mineral density based on a scaling factor.

        Parameters
        ----------
        g : float
            Constant parameter for the model (typically 1.0 (0.9, 1.1)).

        Returns
        -------
        float
            The soil mineral density (kg/cm³), scaled by the factor `g`.
        """
        # g: 1.0 (0.9, 1.1)
        # Arithmetic mean
        srho = 2685.0  # mineral density kg/cm3
        ret = srho * g
        return ret

    @staticmethod
    def Wcr_FRACT(fc, phi_s, g):
        """
        Calculate the fraction of water retention at field capacity (Wcr) based on soil properties.

        Parameters
        ----------
        fc : float
            The field capacity of the soil (m³/m³).
        phi_s : float
            The saturated soil water content (m³/m³).
        g : float
            Constant parameter for the model (typically 1.0 (0.8, 1.2)).

        Returns
        -------
        float
            The fraction of water retention, bounded between a minimum and maximum range.
        """
        # g: 1.0 (0.8, 1.2), ~=70%*fc
        # Arithmetic mean
        fract_min = 0.0001
        fract_max = 1.0

        ret = g * fc / phi_s

        ret[ret > fract_max] = fract_max
        ret[ret < fract_min] = fract_min

        return ret

    @staticmethod
    def wp(phi_s, b_retcurve, psis, g):
        """
        Calculate the wilting point based on Campbell's (1974) equation.

        Parameters
        ----------
        phi_s : float
            The saturated soil water content (m³/m³).
        b_retcurve : float
            The exponent of the retention curve.
        psis : float
            The soil water potential at saturation (kPa).
        g : float
            Constant parameter for the model (typically 1.0 (0.8, 1.2)).

        Returns
        -------
        float
            The wilting point (θ), computed based on the Campbell equation.
        """
        # campbell 1974, ψ = ψc(θ/θs)^-b, saturation condition
        # ψ = ψc(θ/θs)^-b -> ψ/ψc = (θ/θs)^-b -> θ/θs = (ψ/ψc)^(-1/b) -> θ = θs * ψ/ψc^(-1/b)
        # g: 1.0 (0.8, 1.2)
        # Arithmetic mean
        psi_wp = -1500  # -1500~-2000kPa
        ret = g * phi_s * (psi_wp / psis) ** (-1 / b_retcurve)
        return ret

    @staticmethod
    def Wpwp_FRACT(wp, phi_s, g):  # wp: wilting point
        """
        Calculate the fraction of the wilting point moisture content (Wpwp) based on soil properties.

        Parameters
        ----------
        wp : float
            The wilting point moisture content (m³/m³).
        phi_s : float
            The saturated soil water content (m³/m³).
        g : float
            Constant parameter for the model (typically 1.0 (0.8, 1.2)).

        Returns
        -------
        float
            The fraction of the wilting point moisture content, bounded between a minimum and maximum range.
        """
        # g: 1.0 (0.8, 1.2)
        # Arithmetic mean
        fract_min = 0.0001
        fract_max = 1.0

        ret = g * wp / phi_s

        ret[ret > fract_max] = fract_max
        ret[ret < fract_min] = fract_min
        return ret

    @staticmethod
    def rough(g):
        """
        Calculate the soil surface roughness based on a scaling factor.

        Parameters
        ----------
        g : float
            Constant parameter for the model (typically 1.0 (0.9, 1.1)).

        Returns
        -------
        float
            The surface roughness (m), scaled by the factor `g`.
        """
        # g: 1.0 (0.9, 1.1)
        # Arithmetic mean
        ret = 0.001 * g
        return ret

    @staticmethod
    def snow_rough(g):
        """
        Calculate the snow surface roughness based on a scaling factor.

        Parameters
        ----------
        g : float
            Constant parameter for the model (typically 1.0 (0.9, 1.1)).

        Returns
        -------
        float
            The snow surface roughness (m), scaled by the factor `g`.
        """
        # snow roughness of snowpack, 0.001~0.03
        # g: 1.0 (0.9, 1.1)
        ret = 0.0005 * g
        return ret

    # def avg_T():
    #     # read from file
    #     pass

    # def annual_prec():
    #     # read from file
    #     pass

    @staticmethod
    def off_gmt(lon):
        """
        Calculate the offset from GMT based on longitude.

        Parameters
        ----------
        lon : float
            The longitude of the location (degrees).

        Returns
        -------
        float
            The offset from GMT in hours.
        """
        ret = lon * 24 / 360
        return ret

    @staticmethod
    def fs_active(activate=0):
        """
        Activate or deactivate a flag.

        Parameters
        ----------
        activate : int, optional
            A flag to activate or deactivate (default is 0, which means inactive).

        Returns
        -------
        int
            The activation flag value.
        """
        ret = activate
        return ret

    # def resid_moist(): # set as 0
    #     ret = 0.0
    #     return ret
    
    @staticmethod
    def velocity(acc_km2, slope_mean, g1, g2, g3, landcover=None):
        """
        Estimate spatially distributed velocity (m/s) for RVIC using a transfer function.
        Chen, Y., Shi, P., Ji, X., Qu, S., Zhao, L., and Dong, F.: New method to calculate the dynamic factor-flow velocity in Geomorphologic instantaneous unit hydrograph, Scientific Reports, 9, 10.1038/s41598-019-50723-x, 2019.
        Duc, N., Oki, T., and Kanae, S.: A variable streamflow velocity method for global river routing model: Model description and preliminary results, Hydrology and Earth System Sciences Discussions, 4, 10.5194/hessd-4-4389-2007, 2007.
        K, S., M, H., and Doell, P.: Simulating river flow velocity on global scale, Advances in Geosciences, 5, 10.5194/adgeo-5-133-2005, 2005.
        
        Parameters
        ----------
        acc : float
            Flow accumulation / upstream area (km^2).
        slope : float
            Local slope (m/m).
        g1 : float
            Global calibration parameter (scale factor).
        g2 : float
            Exponent for flow accumulation.
        g3 : float
            Exponent for slope.

        Returns
        -------
        float
            Estimated flow velocity in m/s.
        """
        # Transfer function: v = g0 * acc^g1 * slope^g2 (ManningStrickler formula: v = n−1 · R2/3 · S1/2 [m/s])
        # K, S., M, H., and Doell, P.: Simulating river flow velocity on global scale, Advances in Geosciences, 5, 10.5194/adgeo-5-133-2005, 2005.
        # acc: km2, slope: m/m
        #g1, g2, g3: 0.2 (0.01, 0.5), 0.15 (0.1, 0.3), 0.3 (0.2, 0.4)
        # Ensure slope > 0 to avoid zero or negative values
        velocity_min = 0.01
        velocity_max = 3.0
        
        unit_factor = 0.01
        
        slope_safe = np.maximum(slope_mean, 1e-6)
        ret = g1 * (acc_km2 ** g2) * ((slope_safe * unit_factor) ** g3)
        
        if landcover is not None:
            coef = np.ones_like(landcover, dtype=float)
            # coef[landcover==1] = 1.2  # TODO
            # coef[landcover==2] = 0.9
            ret *= coef
        
        ret[ret > velocity_max] = velocity_max
        ret[ret < velocity_min] = velocity_min
        return ret
    
    @staticmethod
    def diffusion(velocity, flow_distance_m, g):
        """
        Estimate diffusion coefficient matrix D from flow velocity and river segment length.
        Yang, Y., Endreny, T. A., and Nowak, D. J. J. J. o. E. s.: Application of advection-diffusion routing model to flood wave propagation: A case study on Big Piney River, Missouri USA, 27, 9-14, 2016.
        D=alpha*v*L
        g: alpha, 0.1, (0.001, 0.5)
        
        Units: D in m^2/s, v in m/s, flow_distance in m.

        Parameters
        ----------
        v : np.ndarray
            Flow velocity matrix (m/s), same shape as the grid.
        flow_distance_m : np.ndarray
            River segment length or flow distance matrix (m), same shape as v.
        alpha : float, optional
            Scaling factor for diffusion coefficient, default 0.1.
            
        Returns
        -------
        D : np.ndarray
            Diffusion coefficient matrix (m^2/s), same shape as input.
        """
        diffusion_min = 10
        diffusion_max = 4000
        
        D = g * velocity * flow_distance_m
        
        ret = D
        
        ret[ret > diffusion_max] = diffusion_max
        ret[ret < diffusion_min] = diffusion_min
        
        return ret
    
class SoilLayerResampler:
    """Resample original soil layers into grouped layers by breakpoints.

    Attributes
    ----------
    orig_depths : numpy.ndarray
        Thickness of original layers.
    n_orig : int
        Number of original layers.
    orig_total : float
        Total original depth.
    orig_cumsum : numpy.ndarray
        Cumulative depth of original layers.
    orig_boundaries : numpy.ndarray
        Layer boundaries with leading zero.
    grouping : dict or None
        Group metadata after :meth:`create_grouping`.

    Examples
    --------
    >>> import numpy as np
    >>> # Original 11 layers
    >>> original_depths = [10,10,10,20,20,30,30,40,50,50,50]
    >>> resampler = SoilLayerResampler(original_depths)
    >>> resampler.create_grouping([2, 6])

    >>> # 1) Create grouping
    >>> grouping = resampler.grouping
    >>> print("Original grouping:")
    Original grouping:
    >>> print("Depths:", grouping["depths"])
    Depths: [ 20.  80. 220.]
    >>> print("Depth percentages:", grouping["depth_percentages"])
    Depth percentages: [0.0625 0.25   0.6875]

    >>> # 2) Scale to new total depth
    >>> scaled_grouping = resampler.scale_grouping(grouping, 500)
    >>> print("Scaled grouping (500cm total):")
    Scaled grouping (500cm total):
    >>> print("Scaled depths:", scaled_grouping["depths"])
    Scaled depths: [ 31.25 125.   343.75]
    >>> print("Boundaries:", scaled_grouping["boundaries"])
    Boundaries: [  0.    31.25 156.25 500.  ]

    >>> # 3) Value conversion
    >>> print("=== Value conversion ===")
    === Value conversion ===
    >>> orig_values = np.array([1,2,3,4,5,6,7,8,9,10,11])
    >>> grouped_values = resampler.convert_to_grouping(orig_values, grouping, method="mean")
    >>> print("Original:", orig_values)
    Original: [ 1  2  3  4  5  6  7  8  9 10 11]
    >>> print("Grouped (mean):", grouped_values)
    Grouped (mean): [1.5 4.5 9. ]
    """
    
    def __init__(self, original_depths, breakpoints=None):
        """Initialize resampler.

        Parameters
        ----------
        original_depths : sequence of float
            Thickness of each original soil layer.
        breakpoints : sequence of int, optional
            Breakpoint indices used to build grouping at initialization.
            Example: ``[2, 6]`` creates three groups from 11 original layers.
        """
        self.orig_depths = np.array(original_depths, dtype=float)
        self.n_orig = len(self.orig_depths)
        self.orig_total = np.sum(self.orig_depths)
        self.orig_cumsum = np.cumsum(self.orig_depths)
        self.orig_boundaries = np.concatenate(([0], self.orig_cumsum))
        if breakpoints is not None:
            self.grouping = self.create_grouping(breakpoints)
        else:
            self.grouping = None
        
    def create_grouping(self, breakpoints):
        """Create grouped-layer metadata from breakpoints.

        Parameters
        ----------
        breakpoints : sequence of int
            Group end indices (exclusive in group construction).

        Returns
        -------
        None
            Grouping is stored in ``self.grouping``.

        Raises
        ------
        ValueError
            If breakpoints are invalid or do not cover full layer range.

        Notes
        -----
        Breakpoints are interpreted as group end indices in the original-layer
        index space. Internally, ``0`` and ``n_orig`` are added automatically.

        Examples
        --------
        >>> resampler = SoilLayerResampler([10,10,10,20,20,30,30,40,50,50,50])
        >>> resampler.create_grouping([2, 6])
        >>> resampler.grouping["grouping_scheme"]
        [[0, 1], [2, 3, 4, 5], [6, 7, 8, 9, 10]]
        """
        # Process breakpoints
        breakpoints = np.unique(np.concatenate(([0], breakpoints, [self.n_orig])))
        
        if not np.all(np.diff(breakpoints) > 0):
            raise ValueError("Breakpoints must be strictly increasing and unique")

        if breakpoints[0] != 0 or breakpoints[-1] != self.n_orig:
            raise ValueError("Breakpoints must cover all layers from 0 to n_orig-1")
        
        # Generate grouping scheme
        grouping_scheme = []
        for i in range(len(breakpoints)-1):
            grouping_scheme.append(list(range(breakpoints[i], breakpoints[i+1])))
        
        # Calculate layer parameters
        new_depths = []
        new_boundaries = [0]
        group_info = []
        
        for group in grouping_scheme:
            total_depth = np.sum(self.orig_depths[group])
            group_start = self.orig_boundaries[group[0]]
            group_end = self.orig_boundaries[group[-1]+1]
            
            new_depths.append(total_depth)
            new_boundaries.append(group_end)
            group_info.append({
                'orig_indices': group,
                'start_depth': group_start,
                'end_depth': group_end,
                'thickness': total_depth,
                'n_orig_layers': len(group)
            })
        
        # Calculate percentages
        new_total = sum(new_depths)
        depth_percentages = np.array(new_depths) / new_total
        
        self.grouping = {
            'n_layers': len(grouping_scheme),
            'depths': np.array(new_depths),
            'boundaries': np.array(new_boundaries),
            'depth_percentages': depth_percentages,
            'total_depth': new_total,
            'group_info': group_info,
            'grouping_scheme': grouping_scheme
        }
        
    def scale_grouping(self, grouping, new_total_depth):
        """Scale grouped layers to a new total depth.

        Parameters
        ----------
        grouping : dict
            Grouping dictionary generated by ``create_grouping``.
        new_total_depth : float
            Target total depth after scaling.

        Returns
        -------
        dict
            Grouping dictionary with updated ``depths`` and ``boundaries``.

        Examples
        --------
        >>> resampler = SoilLayerResampler([10,10,10,20,20,30,30,40,50,50,50])
        >>> resampler.create_grouping([2, 6])
        >>> scaled = resampler.scale_grouping(resampler.grouping, 500.0)
        >>> scaled["depths"]
        array([ 31.25, 125.  , 343.75])
        """
        scaled_depths = grouping['depth_percentages'] * new_total_depth
        scaled_boundaries = np.cumsum(np.concatenate(([0], scaled_depths)))
        
        return {
            **grouping,
            'depths': scaled_depths,
            'boundaries': scaled_boundaries,
            'total_depth': new_total_depth
        }
        
    def convert_to_grouping(self, values, grouping, direction='orig_to_new', method='mean'):
        """Convert values between original layers and grouped layers.

        Parameters
        ----------
        values : array-like
            Input values to convert.
        grouping : dict
            Grouping dictionary from ``create_grouping``.
        direction : {'orig_to_new', 'new_to_orig'}, optional
            Conversion direction.
        method : {'mean', 'sum'}, optional
            Aggregation method used for ``orig_to_new``.

        Returns
        -------
        numpy.ndarray
            Converted values in the target layer space.

        Raises
        ------
        ValueError
            If direction/method is invalid or input length is inconsistent.

        Examples
        --------
        >>> resampler = SoilLayerResampler([10,10,10,20,20,30,30,40,50,50,50])
        >>> resampler.create_grouping([2, 6])
        >>> vals = np.array([1,2,3,4,5,6,7,8,9,10,11])
        >>> resampler.convert_to_grouping(vals, resampler.grouping, method="mean")
        array([1.5, 4.5, 9. ])
        >>> resampler.convert_to_grouping(np.array([1.5, 4.5, 9. ]), resampler.grouping, direction="new_to_orig")
        array([1.5, 1.5, 4.5, 4.5, 4.5, 4.5, 9. , 9. , 9. , 9. , 9. ])
        """
        if direction == 'orig_to_new':
            if len(values) != self.n_orig:
                raise ValueError(f"Expected {self.n_orig} original values")
                
            converted = []
            for group in grouping['grouping_scheme']:
                if method == 'mean':
                    converted.append(np.mean(values[group]))
                elif method == 'sum':
                    converted.append(np.sum(values[group]))
                else:
                    raise ValueError("Method must be 'mean' or 'sum'")
            return np.array(converted)
            
        elif direction == 'new_to_orig':
            if len(values) != grouping['n_layers']:
                raise ValueError(f"Expected {grouping['n_layers']} grouped values")
                
            converted = np.zeros(self.n_orig)
            for i, group in enumerate(grouping['grouping_scheme']):
                converted[group] = values[i]
            return converted
            
        else:
            raise ValueError("Direction must be 'orig_to_new' or 'new_to_orig'")
    
    def get_optimal_grouping(self, target_n_layers, method='equal_thickness'):
        """Generate breakpoint proposal for a target layer count.

        Parameters
        ----------
        target_n_layers : int
            Desired number of grouped layers.
        method : {'equal_thickness', 'equal_layers'}, optional
            Strategy for generating breakpoints.

        Returns
        -------
        list of int
            Breakpoints that can be passed to ``create_grouping``.

        Raises
        ------
        ValueError
            If method is unsupported.

        Notes
        -----
        Returned breakpoints can be passed directly to
        :meth:`create_grouping`.

        Examples
        --------
        >>> resampler = SoilLayerResampler([10,10,10,20,20,30,30,40,50,50,50])
        >>> bp = resampler.get_optimal_grouping(3, method="equal_thickness")
        >>> isinstance(bp, list)
        True
        """
        if method == 'equal_thickness':
            target_depth = self.orig_total / target_n_layers
            breakpoints = []
            cum_depth = 0
            for i in range(1, target_n_layers):
                cum_depth += target_depth
                breakpoints.append(np.argmax(self.orig_cumsum >= cum_depth))
        elif method == 'equal_layers':
            layers_per_group = self.n_orig // target_n_layers
            breakpoints = [i*layers_per_group for i in range(1, target_n_layers)]
        else:
            raise ValueError("Method must be 'equal_thickness' or 'equal_layers'")
        
        # Ensure we cover all layers
        breakpoints = [bp for bp in breakpoints if bp < self.n_orig]
        breakpoints = list(np.unique(breakpoints))
        if breakpoints[-1] != self.n_orig-1:
            breakpoints.append(self.n_orig-1)
        
        return breakpoints


if __name__ == "__main__":
    # Original 11 layers
    original_depths = [10,10,10,20,20,30,30,40,50,50,50]
    resampler = SoilLayerResampler(original_depths)
    resampler.create_grouping([2, 6])
    
    # Create grouping
    grouping = resampler.grouping
    print("Original grouping:")
    print("Depths:", grouping['depths'])
    print("Depth percentages:", grouping['depth_percentages'])
    
    # # Scale to new total depth
    # scaled_grouping = resampler.scale_grouping(grouping, 500)  # Scale to 500cm total
    # print("\nScaled grouping (500cm total):")
    # print("Scaled depths:", scaled_grouping['depths'])
    # print("Boundaries:", scaled_grouping['boundaries'])
    
    # # Value conversion
    # print("\n=== Value conversion ===")
    # orig_values = np.array([1,2,3,4,5,6,7,8,9,10,11])
    # grouped_values = resampler.convert_to_grouping(orig_values, grouping, method='mean')
    # print("Original:", orig_values)
    # print("Grouped (mean):", grouped_values)
    # pass
