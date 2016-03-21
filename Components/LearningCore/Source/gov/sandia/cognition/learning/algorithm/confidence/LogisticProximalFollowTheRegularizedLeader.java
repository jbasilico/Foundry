/*
 * File:            LogisticProximalFollowTheRegularizedLeader.java
 * Authors:         Justin Basilico
 * Project:         Cognitive Foundry
 * 
 * Copyright 2015 Cognitive Foundry. All rights reserved.
 */

package gov.sandia.cognition.learning.algorithm.confidence;

import gov.sandia.cognition.annotation.PublicationReference;
import gov.sandia.cognition.annotation.PublicationType;
import gov.sandia.cognition.learning.algorithm.AbstractSupervisedBatchAndIncrementalLearner;
import gov.sandia.cognition.learning.function.categorization.LinearBinaryCategorizer;
import gov.sandia.cognition.learning.function.scalar.SigmoidFunction;
import gov.sandia.cognition.math.matrix.Vector;
import gov.sandia.cognition.math.matrix.VectorEntry;
import gov.sandia.cognition.math.matrix.VectorFactory;
import gov.sandia.cognition.math.matrix.Vectorizable;
import gov.sandia.cognition.util.ObjectUtil;

/**
 * An implementation of the Proximal Follow-the-Regularized-Leader (FTRL) with
 * per-coordinate learning rates and both L1 and L2 regularization for the
 * logistic loss.
 * 
 * @author  Justin Basilico
 * @since   3.4.3
 */
@PublicationReference(
    title = "Ad Click Prediction: a View from the Trenches",
    author = {"H. Brendan McMahan", "Gary Holt", "D. Sculley", "Michael Young", 
        "Dietmar Ebner", "Julian Grady", "Lan Nie", "Todd Phillips", 
        "Eugene Davydov", "Daniel Golovin", "Sharat Chikkerur", "Dan Liu", 
        "Martin Wattenberg", "Arnar Mar Hrafnkelsson", "Tom Boulos", 
        "Jeremy Kubica"},
    year = 2013,
    publication = "Proceedings of the 19th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD)",
    type=PublicationType.Conference,
    url="http://research.google.com/pubs/pub41159.html")
public class LogisticProximalFollowTheRegularizedLeader
    extends AbstractSupervisedBatchAndIncrementalLearner<Vectorizable, Boolean, LogisticProximalFollowTheRegularizedLeader.Function>
{

    protected double alpha;
    protected double beta;
    protected double l1Regularization;
    protected double l2Regularization;

    @Override
    public Function createInitialLearnedObject()
    {
        return new Function();
    }

    @Override
    public void update(
        final Function target,
        final Vectorizable input,
        final Boolean output)
    {
        if (input != null && output != null)
        {
            this.update(target, input.convertToVector(), (boolean) output);
        }
        // else - Ignore bad inputs.
    }
    
    public void update(
        final Function target,
        final Vector input,
        final boolean label)
    {
// TODO: A lot of boilerplate code for initializing here.
        if (!target.isInitialized())
        {
            // Initialize to a weight vector of zeros.
            final int dimensionality = input.getDimensionality();
            target.initialize(dimensionality);
        }

        // Get the weights to update.
        final Vector weights = target.getWeights();
        
// TODO: Not currently updating the bias.
        final double actual = (label ? 1.0 : 0.0);
        double prediction = target.evaluateAsDouble(input);

        for (final VectorEntry entry : input)
        {
            final int i = entry.getIndex();
            final double x = entry.getValue();
            
            if (x == 0.0)
            {
                // Don't update when the feature is zero.
                continue;
            }
            
            final double wOld = weights.get(i);
            final double zOld = target.cumulativeUpdate.get(i);
            final double nOld = target.sumSquaredGradients.get(i);
            
            // Compute the gradient of the loss with respect to the input.
            final double g = (prediction - actual) * x;
            final double sigma = (Math.sqrt(nOld + g * g) - Math.sqrt(nOld)) / alpha;
            final double zNew = zOld + g - sigma * wOld;
            final double nNew = nOld + g * g;
            
            // Here for simplicty we calculate the new value for the weights.
            // In the paper they derive it from the other terms online.
            final double wNew;
            if (Math.abs(zNew) <= this.l1Regularization)
            {
                wNew = 0.0;
            }
            else
            {
                wNew = -1.0 / ((beta + Math.sqrt(nNew)) / alpha + l2Regularization)
                    * (zNew - Math.signum(zNew) * l1Regularization);
            }
            
            // Update the model parameters.
            weights.set(i, wNew);
            target.cumulativeUpdate.set(i, zNew);
            target.sumSquaredGradients.set(i, nNew);
        }
    }
    
    public static class Function
        extends LinearBinaryCategorizer
    {
// TODO: Make a generalized function?
        
        protected Vector cumulativeUpdate;
        protected Vector sumSquaredGradients;
        
        public Function()
        {
            super();
            
            this.setCumulativeUpdate(null);
            this.setSumSquaredGradients(null);
        }

        @Override
        public Function clone()
        {
            Function clone = (Function) super.clone();
            clone.cumulativeUpdate = ObjectUtil.cloneSafe(this.cumulativeUpdate);
            clone.sumSquaredGradients = ObjectUtil.cloneSafe(this.sumSquaredGradients);
            return clone;
        }
        
        public void initialize(
            final int dimensionality)
        {
            final VectorFactory<?> vectorFactory = VectorFactory.getDenseDefault();
            this.setBias(0.0);
            this.setWeights(vectorFactory.createVector(dimensionality));
            this.setCumulativeUpdate(vectorFactory.createVector(dimensionality));
            this.setSumSquaredGradients(vectorFactory.createVector(
                dimensionality));
        }
        
        @Override
        public double evaluateAsDouble(
            final Vector input)
        {
            return SigmoidFunction.logistic(super.evaluateAsDouble(input));
        }
        
        public boolean isInitialized()
        {
            return this.getWeights() != null;
        }

        public Vector getCumulativeUpdate()
        {
            return this.cumulativeUpdate;
        }

        public void setCumulativeUpdate(
            final Vector cumulativeUpdate)
        {
            this.cumulativeUpdate = cumulativeUpdate;
        }

        public Vector getSumSquaredGradients()
        {
            return this.sumSquaredGradients;
        }

        public void setSumSquaredGradients(
            final Vector sumSquaredGradients)
        {
            this.sumSquaredGradients = sumSquaredGradients;
        }
        
    }
}
