/*
 * To change this license header, choose License Headers in Project Properties.
 * To change this template file, choose Tools | Templates
 * and open the template in the editor.
 */

package gov.sandia.cognition.learning.algorithm.factor.machine;

import gov.sandia.cognition.math.matrix.Vector;
import gov.sandia.cognition.math.matrix.VectorFactory;
import gov.sandia.cognition.util.ArgumentChecker;

/**
 *
 * @author justin
 */
public class FactorizationMachineAdaGradSGDLearner
    extends FactorizationMachineStochasticGradient
{
    public static final double DEFAULT_ADA_GRAD_SMOOTHING = 1e-8;
    
    protected double adaGradSmoothing;
// TODO: This should really be for the whole thing.
    protected transient Vector sumSquaredGradients;

    @Override
    protected boolean initializeAlgorithm()
    {
        if (!super.initializeAlgorithm())
        {
            return false;
        }
        
        this.sumSquaredGradients = VectorFactory.getDenseDefault().createVector(
            this.result.getParameterCount());
        return true;
    }

    public double getLearningRate(
        final int index)
    {
        return this.getLearningRate() / Math.sqrt(this.adaGradSmoothing +
            this.sumSquaredGradients.get(index));
    }

    public double getAdaGradSmoothing()
    {
        return this.adaGradSmoothing;
    }

    public void setAdaGradSmoothing(
        final double adaGradSmoothing)
    {
        ArgumentChecker.assertIsPositive("adaGradSmoothing", adaGradSmoothing);
        this.adaGradSmoothing = adaGradSmoothing;
    }

    
    
    
}
