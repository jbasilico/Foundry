/*
 * File:            AdaptiveGradient.java
 * Authors:         Justin Basilico
 * Project:         Cognitive Foundry
 * 
 * Copyright 2015 Cognitive Foundry. All rights reserved.
 */

package gov.sandia.cognition.learning.algorithm.gradient;

import gov.sandia.cognition.algorithm.initializer.AlgorithmInitializer;
import gov.sandia.cognition.annotation.PublicationReference;
import gov.sandia.cognition.annotation.PublicationType;
import gov.sandia.cognition.learning.data.InputOutputPair;
import gov.sandia.cognition.learning.function.cost.DifferentiableCostFunction;
import gov.sandia.cognition.math.matrix.Vector;
import gov.sandia.cognition.util.ArgumentChecker;
import java.util.Collection;
import java.util.Collections;
import java.util.Random;

/**
 * An implementation of the Adaptive Gradient method (AdaGrad) for doing
 * stochastic optimization of a loss function. It works by having a different
 * learning rate for each parameter in the model that it is learning.
 * 
 * \theta_i += -\eta * g_i / \sqrt(\epsilon + ssg_i)
 * 
 * where ssg_i is the sum of the squared gradients up to step i.
 * 
 * @param <InputType>
 *      The type of input for the evaluator to optimize.
 * @param <OutputType>
 *      The type of output of the evaluator to optimize.
 * @param <DataType>
 *      The type of dataset to perform SGD over.
 * @param <ResultType>
 *      The type of the learned result evaluator.
 * @author  Justin Basilico
 * @since   3.4.3
 */
@PublicationReference(
  title="Adaptive subgradient methods for online learning and stochastic optimization",
  author={"John Duchi", "Elad Hazan", "Yoram Singer"},
  year=2011,
  type=PublicationType.Journal,
  publication="Journal of Machine Learning Research",
  pages={2121, 2159},
  url="http://jmlr.org/papers/volume12/duchi11a/duchi11a.pdf")
public class AdaptiveGradient<InputType, OutputType, DataType extends Collection<? extends InputOutputPair<? extends InputType, OutputType>>, ResultType extends ParameterGradientEvaluator<? super InputType, ? extends OutputType, Vector>>
    extends StochasticGradientDescent<InputType, OutputType, DataType, ResultType>
{
    
    /** The default value for adaptive gradient smoothing is {@value}. */
    public static final double DEFAULT_SMOOTHING = 1e-8;
    
    /** The smoothing term for the adaptive gradient to avoid divide-by-zero.
     *  Cannot be negative. */
    protected double smoothing;
    
    /** The sum of the squared gradients. Used to scale the update across each
     *  dimension to perform the adaptive gradient step. */
    protected transient Vector sumSquaredGradients;
    
    /**
     * Creates a new {@link AdaptiveGradient} with the given 
     * parameters.
     * 
     * @param   costFunction
     *      The cost function to optimize.
     * @param   initializer
     *      The initializer for the model.
     * @param   maxIterations
     *      The maximum number of iterations.
     * @param   learningRate
     *      The learning rate (step size). Must be greater than 0.
     * @param   minChange
     *      The minimum change to keep running the algorithm.
     * @param   smoothing
     *      The smoothing term for the adaptive gradient to avoid divide-by-zero.
     *      Cannot be negative.
     * @param   random 
     *      Random number generator to use.
     */
    public AdaptiveGradient(
        final DifferentiableCostFunction<? super ResultType, ? super Collection<? extends InputOutputPair<? extends InputType, OutputType>>> costFunction,
        final AlgorithmInitializer<? super DataType, ? extends ResultType> initializer,
        final int maxIterations,
        final double learningRate,
        final double minChange,
        final double smoothing,
        final Random random)
    {
        super(costFunction, initializer, maxIterations, learningRate, minChange,
            random);
        
        this.setSmoothing(smoothing);
    }

    @Override
    protected boolean initializeAlgorithm()
    {
        if (!super.initializeAlgorithm())
        {
            return false;
        }

// TODO: Should this force to be dense?
        // Create a zero vector for the sum of squared gradients.
        this.sumSquaredGradients = this.result.convertToVector();
        this.sumSquaredGradients.zero();
        
        return true;
    }
    
    @Override
    protected double step(
        final InputOutputPair<? extends InputType, OutputType> example)
    {
        this.costFunction.setCostParameters(Collections.singletonList(example));
        final Vector update = this.costFunction.computeParameterGradient(
            this.result);
        
        // Loop over the non-zero elements in the gradient.
        update.transformNonZerosEquals((int index, double gradient) -> 
        {
            // Compute the updated sum of squared gradients.
            final double sumSquaredGradient = 
                this.sumSquaredGradients.get(index) + gradient * gradient;
            this.sumSquaredGradients.set(index, sumSquaredGradient);

            return -this.learningRate * gradient 
                / Math.sqrt(this.smoothing + sumSquaredGradient);
        });
        
        final double change = update.norm2();
        this.result.incrementParameterVector(update);
        
        return change;
    }

    @Override
    protected void cleanupAlgorithm()
    {
        this.sumSquaredGradients = null;
        super.cleanupAlgorithm();
    }

    /**
     * Gets the value added to each accumulated sum of squared gradients.
     *
     * @return The nonnegative smoothing term.
     * @since 4.1.0
     */
    public double getSmoothing()
    {
        return this.smoothing;
    }

    /**
     * Sets the smoothing term inside the square root.
     *
     * @param smoothing The smoothing term. Cannot be negative.
     * @since 4.1.0
     */
    public void setSmoothing(
        final double smoothing)
    {
        ArgumentChecker.assertIsNonNegative("smoothing", smoothing);
        this.smoothing = smoothing;
    }
    
    
}
