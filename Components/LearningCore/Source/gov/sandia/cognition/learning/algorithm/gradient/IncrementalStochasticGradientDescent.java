/*
 * File:            IncrementalStochasticGradientDescent.java
 * Authors:         Justin Basilico
 * Project:         Cognitive Foundry
 * 
 * Copyright 2015 Cognitive Foundry. All rights reserved.
 */

package gov.sandia.cognition.learning.algorithm.gradient;

import gov.sandia.cognition.factory.Factory;
import gov.sandia.cognition.factory.PrototypeFactory;
import gov.sandia.cognition.learning.algorithm.AbstractBatchAndIncrementalLearner;
import gov.sandia.cognition.learning.data.InputOutputPair;
import gov.sandia.cognition.learning.function.cost.DifferentiableCostFunction;
import gov.sandia.cognition.math.matrix.Vector;
import gov.sandia.cognition.util.ArgumentChecker;
import java.util.Collection;
import java.util.Collections;

/**
 * Implements an incremental version of the stochastic gradient descent
 * algorithm (SGD). This is often called online gradient descent (OGD).
 * It simply computes the gradient of the parameters and takes a step of
 * the size of the learning rate to update.
 * 
 * @param <InputType>
 *      The type of input into the function to learn. Also the input type of
 *      training examples.
 * @param <OutputType>
 *      The type of output from the function to learn. Also provided as the
 *      label of the training examples.
 * @param <ResultType> 
 *      The type of the learned function. It takes InputType as input and
 *      produces OutputType as output. It also needs to be able to compute the
 *      gradient of its parameters.
 * @author  Justin Basilico
 * @since   3.4.3
 */
public class IncrementalStochasticGradientDescent<InputType, OutputType, ResultType extends ParameterGradientEvaluator<? super InputType, ? extends OutputType, Vector>>
    extends AbstractBatchAndIncrementalLearner<InputOutputPair<? extends InputType, OutputType>, ResultType>
{

    /** The default learning rate is {@value}. */
    public static final double DEFAULT_LEARNING_RATE = 0.1;
    
    /** The cost function to optimize. */
    protected DifferentiableCostFunction<? super ResultType, ? super Collection<? extends InputOutputPair<? extends InputType, OutputType>>> costFunction;
    
    /** The factory for the initial model, which is used at the start of the algorithm.
     */
    protected Factory<? extends ResultType> factory;
    
    /** The learning rate to use. Must be greater than 0. */
    protected double learningRate;

    /**
     * Creates a new {@link IncrementalStochasticGradientDescent}.
     */
    public IncrementalStochasticGradientDescent()
    {
        this(null, null, DEFAULT_LEARNING_RATE);
    }

    public IncrementalStochasticGradientDescent(
        final DifferentiableCostFunction<? super ResultType, ? super Collection<? extends InputOutputPair<? extends InputType, OutputType>>> costFunction,
        final Factory<? extends ResultType> factory,
        final double learningRate)
    {
        super();
        
        this.setCostFunction(costFunction);
        this.setFactory(factory);
        this.setLearningRate(learningRate);
    }
    
    @Override
    public ResultType createInitialLearnedObject()
    {
        return this.factory.create();
    }

    @Override
    public void update(
        final ResultType target,
        final InputOutputPair<? extends InputType, OutputType> data)
    {
// TODO: Would be nice to not need to use side-effect here.
        this.costFunction.setCostParameters(Collections.singletonList(data));
        
        // Comptue the gradient in the parameters.
        final Vector gradient = this.costFunction.computeParameterGradient(
            target);

        // Apply the learning rate and negate since we want to do a descent 
        // step.
        gradient.scaleEquals(-this.learningRate);
        
        // Update the parameter vector.
        target.incrementParameterVector(gradient);
    }

    public DifferentiableCostFunction<? super ResultType, ? super Collection<? extends InputOutputPair<? extends InputType, OutputType>>> getCostFunction()
    {
        return this.costFunction;
    }

    public void setCostFunction(
        DifferentiableCostFunction<? super ResultType, ? super Collection<? extends InputOutputPair<? extends InputType, OutputType>>> costFunction)
    {
        this.costFunction = costFunction;
    }
    
    public Factory<? extends ResultType> getFactory()
    {
        return factory;
    }

    public void setFactory(
        final Factory<? extends ResultType> factory)
    {
        this.factory = factory;
    }
    
    /**
     * Sets the initial object to perform gradient descent on. It will be cloned
     * for learning, so it must have a valid clone method.
     * 
     * @param   initial 
     *      The initial object to learn from.
     */
    public void setInitial(
        final ResultType initial)
    {
        this.factory = new PrototypeFactory<>(initial);
    }
    
    /**
     * Sets the learning rate. This is the scalar value applied to the
     * gradient that determines how much of a step to take in each update.
     * 
     * @return
     *      The learning rate. Must be greater than 0.
     */
    public double getLearningRate()
    {
        return this.learningRate;
    }

    /**
     * Sets the learning rate. This is the scalar value applied to the
     * gradient that determines how much of a step to take in each update.
     * 
     * @param   learningRate 
     *      The learning rate. Must be greater than 0.
     */
    public void setLearningRate(
        final double learningRate)
    {
        ArgumentChecker.assertIsPositive("learningRate", learningRate);
        this.learningRate = learningRate;
    }
    
}
