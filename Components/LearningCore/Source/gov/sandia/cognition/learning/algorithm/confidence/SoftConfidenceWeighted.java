/*
 * File:            SoftConfidenceWeighted.java
 * Authors:         Justin Basilico
 * Project:         Cognitive Foundry
 * 
 * Copyright 2015 Cognitive Foundry. All rights reserved.
 */

package gov.sandia.cognition.learning.algorithm.confidence;

import gov.sandia.cognition.annotation.PublicationReference;
import gov.sandia.cognition.annotation.PublicationType;
import gov.sandia.cognition.learning.algorithm.AbstractSupervisedBatchAndIncrementalLearner;
import gov.sandia.cognition.learning.function.categorization.DefaultConfidenceWeightedBinaryCategorizer;
import gov.sandia.cognition.math.matrix.Matrix;
import gov.sandia.cognition.math.matrix.MatrixFactory;
import gov.sandia.cognition.math.matrix.Vector;
import gov.sandia.cognition.math.matrix.VectorFactory;
import gov.sandia.cognition.math.matrix.Vectorizable;
import gov.sandia.cognition.statistics.distribution.UnivariateGaussian;
import gov.sandia.cognition.util.ArgumentChecker;

/**
 * Implements the Soft Confidence-Weighted (SCA) incremental learning algorithm.
 * 
 * @author  Justin Basilico
 * @since   3.4.3
 */
@PublicationReference(
  title="Exact Soft Confidence-Weighted Learning",
  author={"Jialei Wang", "Peilin Zhao", "Steven Hoi"},
  year=2012,
  type=PublicationType.Conference,
  publication="ICML",
  url="http://icml.cc/2012/papers/86.pdf")
public abstract class SoftConfidenceWeighted
    extends AbstractSupervisedBatchAndIncrementalLearner<Vectorizable, Boolean, DefaultConfidenceWeightedBinaryCategorizer>
{
// TODO: Come up with good initial parameters.    
    public static final double DEFAULT_C = 1.0;
    public static final double DEFAULT_ETA = 0.75;
    protected double c;
    

    protected double eta;
    
// These are derived from eta:    
    protected double phi;
    protected double psi;
    protected double xi;
    public SoftConfidenceWeighted()
    {
        this(DEFAULT_C, DEFAULT_ETA);
    }
    
    public SoftConfidenceWeighted(
        final double c,
        final double eta)
    {
        super();
        
        this.setC(c);
        this.setEta(eta);
    }
    
    @Override
    public DefaultConfidenceWeightedBinaryCategorizer createInitialLearnedObject()
    {
        return new DefaultConfidenceWeightedBinaryCategorizer();
    }

    @Override
    public void update(
        final DefaultConfidenceWeightedBinaryCategorizer target,
        final Vectorizable input,
        final Boolean output)
    {
        if (input != null && output != null)
        {
            this.update(target, input.convertToVector(), (boolean) output);
        }
    }
    
    public void update(
        final DefaultConfidenceWeightedBinaryCategorizer target,
        final Vector input,
        final boolean label)
    {
// TODO: A lot of the algorithm is the same as the AROW but with different alpha and beta computation. Maybe they should be merged?

        // Get the mean and variance of the thing we will learn, which are
        // the parameters we will update.
        final Vector mean;
        final Matrix covariance;
        if (!target.isInitialized())
        {
            // Initialize the mean to zero and the variance to the default value
            // that we were given.
            final int dimensionality = input.getDimensionality();
            mean = VectorFactory.getDenseDefault().createVector(dimensionality);
            covariance = MatrixFactory.getDenseDefault().createIdentity(
                dimensionality, dimensionality);

            target.setMean(mean);
            target.setCovariance(covariance);
        }
        else
        {
            mean = target.getMean();
            covariance = target.getCovariance();
        }

        // Compute the predicted and actual values.
        final double predicted = input.dotProduct(mean);
        final double actual = label ? +1.0 : -1.0;

        // Now compute the margin (m_t) and variance (v_t).
        final double margin = actual * predicted;
        
        final boolean error = margin < 1.0;
        if (error)
        {
            final Vector covarianceTimesInput = input.times(covariance);
            final double marginVariance = covarianceTimesInput.dotProduct(input);
            
            double m = margin;
            double v = marginVariance;
            final double alpha = this.calculateAlpha(m, v);
            final double beta = this.calculateBeta(m, v, alpha);

            final Vector meanUpdate = input.times(covariance);
            meanUpdate.scaleEquals(alpha * actual);
            mean.plusEquals(meanUpdate);
            
            final Matrix covarianceUpdate = covarianceTimesInput.outerProduct(
                covarianceTimesInput);
            covarianceUpdate.scaleEquals(-beta);
            covariance.plusEquals(covarianceUpdate);
        }

    }
    
    protected abstract double calculateAlpha(
        final double m,
        final double v);
    
    protected abstract double calculateBeta(
        final double m,
        final double v,
        final double alpha);

    public double getC()
    {
        return this.c;
    }

    public void setC(
        final double c)
    {
        ArgumentChecker.assertIsPositive("c", c);
        this.c = c;
    }

    public double getEta()
    {
        return this.eta;
    }

    public void setEta(
        final double eta)
    {
        ArgumentChecker.assertIsPositive("eta", eta);
        this.eta = eta;
        this.phi = UnivariateGaussian.CDF.Inverse.evaluate(this.eta, 0.0, 1.0);
        
        this.psi = 1.0 + (this.phi * this.phi) / 2.0;
        this.xi = 1.0 + this.phi * this.phi;
    }

    public double getPhi()
    {
        return this.phi;
    }
    
// TODO: Should the base class be abstract and this implement the methods or
// should this be removed?
    public static class LinearSoftMargin
        extends SoftConfidenceWeighted
    {
        
        public LinearSoftMargin()
        {
            this(DEFAULT_C, DEFAULT_ETA);
        }

        public LinearSoftMargin(
            final double c,
            final double eta)
        {
            super(c, eta);
        }
        
        @Override
        protected double calculateAlpha(
            final double m,
            final double v)
        {
            return Math.min(this.c, 
                    Math.max(0, (-m * psi + 
                    Math.sqrt((m * m * phi * phi * phi * phi) / 4.0 + v * phi * phi * xi))/ (v * xi)));
        }

        @Override
        protected double calculateBeta(
            final double m,
            final double v,
            final double alpha)
        {
            final double u = 0.25 * Math.pow(-alpha * v * phi + Math.sqrt(alpha * alpha * v * v * phi * phi + 4 * v), 2);
            return alpha * phi / (Math.sqrt(u) + v * alpha * phi);
        }

    }
    
    public static class QuadraticSoftMargin
        extends SoftConfidenceWeighted
    {
        
        public QuadraticSoftMargin()
        {
            this(DEFAULT_C, DEFAULT_ETA);
        }

        public QuadraticSoftMargin(
            final double c,
            final double eta)
        {
            super(c, eta);
        }

        @Override
        protected double calculateAlpha(
            final double m,
            final double v)
        {
            final double n = v + 1.0 / (2.0 * c);
            return Math.max(0, (-(2.0 * m * n + phi * phi * m * v) + 
                phi * Math.sqrt(phi * phi * m * m * v * v
                    + 4.0 * n * v * (n + v * phi * phi)))
                / (2.0 * (n * n + n * v * phi * phi)));
        }

        @Override
        protected double calculateBeta(
            final double m,
            final double v,
            final double alpha)
        {
// TODO: u is shared between two implementations.
            final double u = 0.25 * Math.pow(-alpha * v * phi +
                Math.sqrt(alpha * alpha * v * v * phi * phi + 4.0 * v), 2);
            return alpha * phi / (Math.sqrt(u) + v * alpha * phi);
        }
        
    }
    
}
